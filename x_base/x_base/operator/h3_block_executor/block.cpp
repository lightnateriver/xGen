// Experimental H3 block executor. Host orchestration only; existing device kernels.
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/StreamGuard.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUEvent.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <array>
#include <atomic>
#include <mutex>

namespace py = pybind11;
using at::Tensor;
using namespace at::indexing;

// Resolve dispatcher schemas once, preserving defaults of the installed version.
struct NativeOp {
    c10::OperatorHandle handle;
    explicit NativeOp(const char* name) : handle(c10::Dispatcher::singleton().findSchemaOrThrow(name, "")) {}
    std::vector<c10::IValue> call(std::initializer_list<std::pair<const char*, c10::IValue>> values) const {
        std::vector<c10::IValue> stack;
        for (const auto& arg : handle.schema().arguments()) {
            bool found = false;
            for (const auto& value : values) if (arg.name() == value.first) {
                stack.push_back(value.second); found = true; break;
            }
            if (!found) {
                TORCH_CHECK(arg.default_value().has_value(), "Missing native argument ", arg.name());
                stack.push_back(*arg.default_value());
            }
        }
        handle.callBoxed(&stack);
        return stack;
    }
};

class H3BlockExecutor {
    std::vector<Tensor> weights_, scales_, norms_;
    std::vector<std::optional<Tensor>> biases_;
    std::vector<double> eps_;
    c10::intrusive_ptr<c10d::ProcessGroup> group_;
    c10_npu::NPUStream comm_;
    NativeOp quant_{"npu::npu_dynamic_quant"};
    NativeOp matmul_{"npu::npu_quant_matmul"};
    NativeOp rms_{"npu::npu_rms_norm"};
    NativeOp attention_{"vc_laser_full_chain::forward"};
    std::recursive_mutex mutex_;
    std::atomic<uint64_t> calls_{0};
    std::vector<Tensor>* trace_ = nullptr;
    Tensor checkpoint(const Tensor& value) {
        if (trace_) trace_->push_back(value);
        return value;
    }

    std::pair<Tensor, Tensor> quantize(const Tensor& x) const {
        auto result = quant_.call({{"input", x.reshape({-1, x.size(-1)})}});
        return {result[0].toTensor(), result[1].toTensor()};
    }
    Tensor project(int i, const Tensor& q, const Tensor& scale, int64_t b, int64_t s) const {
        auto result = matmul_.call({{"x1", q}, {"x2", weights_[i].t()},
            {"scale", scales_[i]}, {"pertoken_scale", scale},
            {"bias", biases_[i] ? c10::IValue(*biases_[i]) : c10::IValue()},
            {"output_dtype", int64_t(at::kBFloat16)}});
        return result[0].toTensor().reshape({b, s, weights_[i].size(0)});
    }
    Tensor project(int i, const Tensor& x) const {
        auto [q, scale] = quantize(x);
        return project(i, q, scale, x.size(0), x.size(1));
    }
    Tensor norm(const Tensor& x, int i) const {
        // xGen patches F.rms_norm to this fused NPU operator. The generic ATen
        // RMSNorm entry has different rounding and is not a numerical substitute.
        auto result = rms_.call({{"self", x}, {"input", x}, {"gamma", norms_[i]},
                                 {"weight", norms_[i]}, {"epsilon", eps_[i]}});
        return result[0].toTensor();
    }
    Tensor rotary(const Tensor& x, const Tensor& cos, const Tensor& sin) const {
        // Match Diffusers BF16 intermediates, rotate_half and partial 96/128 RoPE.
        int64_t d = cos.size(-1);
        auto rot = x.slice(-1, 0, d);
        auto half = rot.chunk(2, -1);
        auto rotated = at::cat({-half[1], half[0]}, -1);
        auto c = cos.to(x.scalar_type()).unsqueeze(0).unsqueeze(2);
        auto s = sin.to(x.scalar_type()).unsqueeze(0).unsqueeze(2);
        return at::cat({rot * c + rotated * s, x.slice(-1, d)}, -1).contiguous();
    }
    void exchange(Tensor& output, Tensor& input) const {
        std::vector<int64_t> split;
        c10d::AllToAllOptions opts;
        opts.asyncOp = false;
        group_->alltoall_base(output, input, split, split, opts)->wait();
    }
    Tensor phaa(const Tensor& q, const Tensor& k, const Tensor& v, int64_t pad) {
        auto compute = c10_npu::getCurrentNPUStream(q.device().index());
        const int64_t b = q.size(0), seq = q.size(1), world = group_->getSize();
        const std::array<int64_t, 2> chunks{4, 3};
        std::array<std::array<Tensor, 3>, 2> send, recv;
        std::array<Tensor, 2> returned, outgoing;
        std::array<c10_npu::NPUEvent, 2> gathered, attended;
        // Keep all cross-stream storage until the original final host join.
        int64_t offset = 0;
        std::array<Tensor, 3> qkv{q, k, v};
        for (int c = 0; c < 2; ++c) {
            for (int t = 0; t < 3; ++t) {
                auto view = qkv[t].reshape({b, seq, world, 7, 128});
                send[c][t] = view.slice(3, offset, offset + chunks[c]).permute({2,1,0,3,4}).contiguous();
                recv[c][t] = at::empty({world, seq, b, chunks[c], 128}, q.options());
            }
            returned[c] = at::empty({world, seq, b, chunks[c] * 128}, q.options());
            offset += chunks[c];
        }
        c10_npu::NPUEvent packed;
        packed.record(compute); packed.block(comm_);
        auto gather = [&](int c) {
            c10::StreamGuard guard(comm_.unwrap());
            for (int t = 0; t < 3; ++t) exchange(recv[c][t], send[c][t]);
            gathered[c].record(comm_);
        };
        gather(0);
        for (int c = 0; c < 2; ++c) {
            gathered[c].block(compute);
            auto unpack = [&](const Tensor& x) {
                auto view = x.flatten(0,1).permute({1,2,0,3});
                return pad ? view.narrow(2, 0, world * seq - pad) : view;
            };
            auto out = attention_.call({{"q", unpack(recv[c][0])}, {"k", unpack(recv[c][1])},
                                        {"v", unpack(recv[c][2])}})[0].toTensor();
            if (pad) out = at::cat({out, at::zeros({b,chunks[c],pad,128}, out.options())}, 2);
            outgoing[c] = out.reshape({b,chunks[c],world,seq,128}).permute({2,3,0,1,4}).flatten(-2,-1);
            attended[c].record(compute);
            // Original PHAA submits the next gather before the current return.
            if (c == 0) gather(1);
            {
                c10::StreamGuard guard(comm_.unwrap());
                attended[c].block(comm_);
                exchange(returned[c], outgoing[c]);
            }
        }
        comm_.synchronize();
        return checkpoint(at::cat({returned[0].permute({2,1,0,3}), returned[1].permute({2,1,0,3})}, 3).flatten(-2,-1));
    }

public:
    H3BlockExecutor(std::vector<Tensor> weights, std::vector<Tensor> scales,
        std::vector<std::optional<Tensor>> biases, std::vector<Tensor> norms,
        std::vector<double> eps, c10::intrusive_ptr<c10d::ProcessGroup> group,
        int64_t comm_id, int64_t device)
        : weights_(std::move(weights)), scales_(std::move(scales)), norms_(std::move(norms)),
          biases_(std::move(biases)), eps_(std::move(eps)), group_(std::move(group)),
          comm_(c10_npu::NPUStream::unpack3(comm_id, device, c10::DeviceType::PrivateUse1)) {
        TORCH_CHECK(weights_.size()==6 && scales_.size()==6 && biases_.size()==6,
                    "Six INT8 Q/K/V/out/up/down projections required");
        TORCH_CHECK(norms_.size()==4 && eps_.size()==4 && group_->getSize()==8,
                    "Four RMSNorms and SP8 required");
        for (int i=0; i<6; ++i) {
            TORCH_CHECK(weights_[i].scalar_type()==at::kChar && weights_[i].dim()==2,
                        "INT8 matrix weight required");
            TORCH_CHECK(scales_[i].scalar_type()==at::kFloat && scales_[i].numel()==weights_[i].size(0),
                        "FP32 per-output scale required");
            TORCH_CHECK(weights_[i].device()==comm_.device() && scales_[i].device()==comm_.device(),
                        "Weights and stream must share a device");
        }
        TORCH_CHECK(weights_[0].size(0)==7168 && weights_[1].size(0)==7168 && weights_[2].size(0)==7168,
                    "56 heads of width 128 required");
        TORCH_CHECK(weights_[3].size(1)==7168 && weights_[4].size(0)==28672 && weights_[5].size(1)==14336,
                    "H3 projection geometry required");
    }

    Tensor run(const Tensor& x, const std::vector<Tensor>& tables, const Tensor& indices,
               const Tensor& cos, const Tensor& sin, int64_t pad) {
        std::lock_guard<std::recursive_mutex> lock(mutex_);
        at::NoGradGuard no_grad;
        c10::OptionalDeviceGuard device_guard(x.device());
        TORCH_CHECK(x.device()==comm_.device() && x.scalar_type()==at::kBFloat16 && x.dim()==3 && x.size(0)==1,
                    "BF16 [1,S,H] on the prepared device required");
        TORCH_CHECK(tables.size()==6 && indices.scalar_type()==at::kLong && indices.numel()==x.size(1),
                    "Six prepared AdaLN tables and INT64 row indices required");
        TORCH_CHECK(cos.sizes()==sin.sizes() && cos.dim()==2 && cos.size(0)==x.size(1) && cos.size(1)==96,
                    "Partial RoPE [S,96] required");
        TORCH_CHECK(pad>=0 && pad<group_->getSize() && x.size(1)*8>pad, "Invalid SP tail padding");
        auto current = c10_npu::getCurrentNPUStream(x.device().index());
        // Borrowed tensors may have been produced on another stream. New local
        // outputs stay protected by their allocation stream and the PHAA join.
        for (const auto& t : tables) c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), current);
        for (const auto& t : {x,indices,cos,sin}) c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), current);
        auto affine = [&](const Tensor& value, int shift, int scale) {
            return value * (1.0 + tables[scale].index_select(0, indices)) + tables[shift].index_select(0, indices);
        };
        auto n = checkpoint(norm(x, 0));
        n = checkpoint(affine(n, 0, 1));
        auto [qi, qs] = quantize(n);
        checkpoint(qi);checkpoint(qs);
        auto q = project(0,qi,qs,x.size(0),x.size(1)).reshape({1,x.size(1),56,128});
        auto k = project(1,qi,qs,x.size(0),x.size(1)).reshape({1,x.size(1),56,128});
        auto v = project(2,qi,qs,x.size(0),x.size(1)).reshape({1,x.size(1),56,128});
        checkpoint(q);checkpoint(k);checkpoint(v);
        q=checkpoint(norm(q,2));k=checkpoint(norm(k,3));
        q = checkpoint(rotary(q, cos, sin)); k = checkpoint(rotary(k, cos, sin));
        auto branch = checkpoint(project(3, phaa(q,k,v,pad)));
        auto residual = checkpoint(x + tables[2].index_select(0,indices) * branch);
        auto n2=checkpoint(norm(residual,1));
        auto n2a=checkpoint(affine(n2,3,4));
        auto u = checkpoint(project(4,n2a));
        auto parts = u.chunk(2,-1);
        auto activation=checkpoint(parts[0] * at::silu(parts[1]));
        branch = checkpoint(project(5, activation));
        ++calls_;
        return checkpoint(residual + tables[5].index_select(0,indices) * branch);
    }
    std::vector<Tensor> debug(const Tensor& x,const std::vector<Tensor>& tables,const Tensor& indices,
                              const Tensor& cos,const Tensor& sin,int64_t pad) {
        std::lock_guard<std::recursive_mutex> lock(mutex_);
        TORCH_CHECK(trace_==nullptr,"Debug execution already active");
        std::vector<Tensor> values;
        trace_=&values;
        try {run(x,tables,indices,cos,sin,pad);trace_=nullptr;}
        catch (...) {trace_=nullptr;throw;}
        return values;
    }
    uint64_t calls() const { return calls_.load(); }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<H3BlockExecutor>(m,"H3BlockExecutor")
        .def(py::init<std::vector<Tensor>,std::vector<Tensor>,std::vector<std::optional<Tensor>>,
             std::vector<Tensor>,std::vector<double>,c10::intrusive_ptr<c10d::ProcessGroup>,int64_t,int64_t>())
        .def("run",&H3BlockExecutor::run,py::call_guard<py::gil_scoped_release>())
        .def("debug",&H3BlockExecutor::debug,py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("calls",&H3BlockExecutor::calls);
}
