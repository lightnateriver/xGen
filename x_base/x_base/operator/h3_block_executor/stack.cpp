// H3 resident 50-layer SP8 inference. Schedule existing device kernels and HCCL.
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
#include <optional>
#include <unordered_map>
#include <cmath>

namespace py = pybind11;
using at::Tensor;
using namespace at::indexing;

// Resolve dispatcher schemas once, preserving defaults of the installed version.
struct NativeOp {
    c10::OperatorHandle handle;
    explicit NativeOp(const char* name) : handle(c10::Dispatcher::singleton().findSchemaOrThrow(name, "")) {}
    std::vector<c10::IValue> pos(std::vector<c10::IValue> stack) const {
        const auto& args=handle.schema().arguments();
        TORCH_CHECK(stack.size()<=args.size(), "Too many native arguments");
        while(stack.size()<args.size()) {
            TORCH_CHECK(args[stack.size()].default_value().has_value(), "Missing native default");
            stack.push_back(*args[stack.size()].default_value());
        }
        handle.callBoxed(&stack);return stack;
    }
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
    int64_t mode_=0, vector_blocks_=40;
    // Bits select QKV, output projection, FFN up, FFN down respectively.
    int64_t gemm_mask_=0;
    int64_t leading_heads_=4;
    bool fuse_norm1_=false;
    std::array<int64_t,4> fast_counts_{};
    std::unordered_map<std::string,std::unique_ptr<NativeOp>> operators_;
    std::vector<Tensor> pool_, magic_;
    std::optional<c10_npu::NPUStream> vq_stream_;
    bool unpack_on_vq_ = false;
    NativeOp& op(const char* name) {
        auto& p=operators_[name];if(!p)p=std::make_unique<NativeOp>(name);return *p;
    }

    std::atomic<uint64_t> calls_{0};
    std::pair<Tensor, Tensor> quantize(const Tensor& x) const {
        auto result = quant_.call({{"input", x.reshape({-1, x.size(-1)})}});
        return {result[0].toTensor(), result[1].toTensor()};
    }
    Tensor project(int i, const Tensor& q, const Tensor& scale, int64_t b, int64_t s) {
        const int slot = i<3 ? 0 : i-2;
        if (mode_==2 && (gemm_mask_ & (1 << slot))) {
            TORCH_CHECK(!biases_[i] && b==1 && q.dim()==2 && q.size(0)==s,
                        "Fast path requires bias-free resident NZ weights and flat quantized rows");
            const auto* name = i<3 ? "h3_mem_noself_fine::run"
                              : i==4 ? "h3_mem_noself_dispatch::linear"
                                     : "h3_mem_noself_outdown::run";
            const int64_t arg0 = i<3 ? 4 : i==4 ? 16 : i==3 ? 2 : 3;
            const int64_t arg1 = i<3 ? 2 : i==4 ? 1 : 4;
            auto y = op(name).pos({q,weights_[i],scales_[i],scale,arg0,arg1})[0].toTensor();
            ++fast_counts_[slot];
            return y.view({b,s,weights_[i].size(0)});
        }
        auto result = matmul_.call({{"x1", q}, {"x2", weights_[i].t()},
            {"scale", scales_[i]}, {"pertoken_scale", scale},
            {"bias", biases_[i] ? c10::IValue(*biases_[i]) : c10::IValue()},
            {"output_dtype", int64_t(at::kBFloat16)}});
        return result[0].toTensor().reshape({b, s, weights_[i].size(0)});
    }
    Tensor project(int i, const Tensor& x) {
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
    void exchange(Tensor& output, Tensor& input) const {
        std::vector<int64_t> split;
        c10d::AllToAllOptions opts;
        opts.asyncOp = false;
        group_->alltoall_base(output, input, split, split, opts)->wait();
    }
    // The V path has no normalization or RoPE. Enqueue it before Q and K.
    Tensor early_value(const Tensor& qi, const Tensor& qs, const Tensor& cos,
                       const Tensor& sin, int64_t seq, int64_t pad) {
        auto compute = c10_npu::getCurrentNPUStream(qi.device().index());
        const int64_t b = 1, world = group_->getSize();
        const std::array<int64_t, 2> chunks{leading_heads_, 7-leading_heads_};
        std::array<std::array<Tensor, 3>, 2> send, recv;
        std::array<Tensor, 2> returned, outgoing;
        std::array<c10_npu::NPUEvent, 2> gathered, attended, values_ready, qk_ready;
        auto pack = [&](const Tensor& x, int c, int part) {
            auto view = x.reshape({b,seq,world,7,128});
            const int64_t begin = c == 0 ? 0 : chunks[0];
            send[c][part] = view.slice(3, begin, begin + chunks[c]).permute({2,1,0,3,4}).contiguous();
            recv[c][part] = at::empty_like(send[c][part]);
        };
        auto v = project(2,qi,qs,b,seq);
        for (int c=0; c<2; ++c) {
            pack(v,c,2);
            values_ready[c].record(compute);
            c10::StreamGuard guard(comm_.unwrap());
            values_ready[c].block(comm_);
            exchange(recv[c][2],send[c][2]);
        }
        auto q = norm(project(0,qi,qs,b,seq).reshape({b,seq,56,128}),2);
        auto k = norm(project(1,qi,qs,b,seq).reshape({b,seq,56,128}),3);
        auto rope = op("h3_phaa_partial_rope::partial_rope_pair").pos(
            {q,k,cos,sin,int64_t(32),vector_blocks_});
        for (int c=0; c<2; ++c) {
            pack(rope[0].toTensor(),c,0);
            pack(rope[1].toTensor(),c,1);
            returned[c] = at::empty({world,seq,b,chunks[c]*128},q.options());
            qk_ready[c].record(compute);
            c10::StreamGuard guard(comm_.unwrap());
            qk_ready[c].block(comm_);
            for (int t=0; t<2; ++t) exchange(recv[c][t],send[c][t]);
            gathered[c].record(comm_);
        }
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
            {
                c10::StreamGuard guard(comm_.unwrap());
                attended[c].block(comm_);
                exchange(returned[c], outgoing[c]);
            }
        }
        // Retire this block before the next layer queues another set of
        // cross-stream HCCL buffers. The wait is local to the communication stream.
        comm_.synchronize();
        return at::cat({returned[0].permute({2,1,0,3}), returned[1].permute({2,1,0,3})}, 3).flatten(-2,-1);
    }


    std::vector<c10::IValue> norm_affine(const Tensor& x, const std::vector<Tensor>& t,
                                       const Tensor& idx, bool fast) {
        return op(fast ? "h3_quanta2a_ops::f2bc_fast_norm" : "h3_phaa_nq2_cached::fused")
            .pos({x,norms_[0],t[1],t[0],idx,eps_[0],vector_blocks_});
    }
    Tensor fused_gate(const Tensor& x,const Tensor& branch,const Tensor& gate,const Tensor& idx) {
        return op("h3_phaa_gate_residual::gate_residual")
            .pos({x,branch,gate,idx,int64_t(5376),vector_blocks_})[0].toTensor();
    }
    Tensor fused_ffn(const Tensor& q,const Tensor& scale,int64_t sq,bool fast) {
        auto u=project(4,q,scale,1,sq);
        auto qr=fast ? op("h3_quanta2a_ops::swiglu_fast").pos({u,int64_t(4800),int64_t(40)})
                     : op("h3_phaa_fusion_quant_reuse::swiglu_quantize").pos({u,int64_t(4096),int64_t(40),int64_t(1)});
        return project(5,qr[0].toTensor(),qr[1].toTensor(),1,sq);
    }
    c10::intrusive_ptr<c10d::Work> asynchronous(Tensor& output,Tensor input,bool async=true) {
        std::vector<int64_t> splits;c10d::AllToAllOptions options;options.asyncOp=async;
        auto work=group_->alltoall_base(output,input,splits,splits,options);
        if (!async) work->wait();
        return work;
    }
    Tensor pipelined_attention(const Tensor& qin,const Tensor& scale,const Tensor& cos,
                               const Tensor& sin,int64_t sq,int64_t pad,int64_t step) {
        TORCH_CHECK(pool_.size()==8 && magic_.size()==2 && sq%128==0,"Prepared equal-SP8 C9 pool required");
        const int64_t real=8*sq-pad, padded=8*sq, ext=sq+((sq/128)*32+127)/128;
        const int64_t valid=std::max(int64_t(0),std::min(sq,real-group_->getRank()*sq));
        for(const auto& t:pool_)c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(),c10_npu::getCurrentNPUStream(t.device().index()));
        TORCH_CHECK(pool_[0].sizes()==at::IntArrayRef({8,7,sq,128}) && pool_[1].size(2)==ext,"Pool geometry mismatch");
        auto c=cos.contiguous(),s=sin.contiguous();
        const bool i8=step>=1 && step<=999, p7=i8 && step>=3;
        const int64_t kv=((real+4095)/4096)*4096;
        TORCH_CHECK(!i8 || (kv>=4096 && kv<=262144 && padded%256==0),"INT8 PV admission mismatch");
        std::vector<int64_t> sp(8,sq);
        std::vector<c10::IValue> packed;
        auto unpack_vq = [&] {
            if(i8)packed=op("h3_quanta2a_ops::post_a2a_unpack_vq_int8v5_uneven").pos({pool_[1],pool_[0],int64_t(7),sp,real,int64_t(p7?132:32),vector_blocks_});
            else if(sq%1024==0)packed=op("h3_quanta2a_ops::post_a2a_unpack_vq_pack").pos({pool_[1],pool_[0],sq,vector_blocks_});
            else packed=op("h3_quanta2a_ops::post_a2a_unpack_vq_pack_uneven").pos({pool_[1],pool_[0],int64_t(7),sp,vector_blocks_});
        };
        const auto compute = c10_npu::getCurrentNPUStream(qin.device().index());
        c10_npu::NPUEvent v_ready, q_ready, vq_done;
        Tensor vs;
        std::vector<c10::IValue> qr;
        c10::intrusive_ptr<c10d::Work> wv, wq;
        auto v=project(2,qin,scale,1,sq).reshape({1,sq,56,128}).contiguous();
        auto send_v = [&] {
            vs=op("h3_quanta2a_ops::v_pack_bhsd").pos({v,valid,vector_blocks_})[0].toTensor();
            wv=asynchronous(pool_[0],vs);
        };
        // The side stream sees V before Q projection, and Q before K projection.
        // Keep every collective on the original group in V, Q, K0..2, O0..2 order.
        if (vq_stream_) {
            TORCH_CHECK(vq_stream_->unwrap()!=compute.unwrap(), "VQ stream must differ from compute");
            v_ready.record(compute);
            c10::StreamGuard guard(vq_stream_->unwrap());
            v_ready.block(*vq_stream_);
            for (const Tensor& t : {v, pool_[0], pool_[1]})
                c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), *vq_stream_);
            send_v();
        } else send_v();
        auto q=project(0,qin,scale,1,sq).reshape({1,sq,56,128}).contiguous();
        auto send_q = [&] {
            qr=op("h3_quanta2a_ops::qk_single_v2").pos({q,norms_[2],c,s,valid,eps_[2],int64_t(5),vector_blocks_});
            wq=asynchronous(pool_[1],qr[0].toTensor().view({8,7,ext,128}));
        };
        if (vq_stream_) {
            q_ready.record(compute);
            c10::StreamGuard guard(vq_stream_->unwrap());
            q_ready.block(*vq_stream_);
            for (const Tensor& t : {q, c, s, norms_[2]})
                c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), *vq_stream_);
            send_q();
            wv->wait();
            wq->wait();
            if (unpack_on_vq_) unpack_vq();
            vq_done.record(*vq_stream_);
        } else send_q();
        auto k=project(1,qin,scale,1,sq).reshape({1,sq,56,128}).contiguous();
        const std::array<int64_t,3> chunks{pool_[2].size(1),pool_[3].size(1),pool_[4].size(1)};
        TORCH_CHECK(chunks[0]+chunks[1]+chunks[2]==7, "Invalid head split");
        std::array<c10::intrusive_ptr<c10d::Work>,3> wk;
        std::array<Tensor,3> sends;
        int64_t off=0;
        for(int i=0;i<3;++i) {
            auto kr=op("h3_quanta2a_ops::qk_single_v2_head_slice").pos({k,norms_[3],c,s,int64_t(8),off,chunks[i],valid,eps_[2],int64_t(5),vector_blocks_});
            sends[i]=kr[0].toTensor();wk[i]=asynchronous(pool_[2+i],sends[i]);off+=chunks[i];
        }
        if (vq_stream_) {
            vq_done.block(compute);
            for (const auto& value : packed)
                c10_npu::NPUCachingAllocator::recordStream(value.toTensor().storage().data_ptr(),compute);
        } else {
            wv->wait();
            wq->wait();
        }
        if (!unpack_on_vq_) unpack_vq();
        auto qi=packed[0].toTensor(),vh=packed[1].toTensor(),qs=packed[2].toTensor();
        std::array<c10::intrusive_ptr<c10d::Work>,3> wo;
        std::array<Tensor,3> os;
        off=0;
        for(int i=0;i<3;++i) {
            wk[i]->wait();std::vector<c10::IValue> kp;
            if(i8)kp=op("h3_quanta2a_ops::post_a2a_unpack_k_pack_kgroup_uneven").pos({pool_[2+i],chunks[i],sp,int64_t(step>=3?32:1),kv,real,vector_blocks_});
            else if(sq%1024==0)kp=op("h3_quanta2a_ops::post_a2a_unpack_k_pack").pos({pool_[2+i],sq,vector_blocks_});
            else kp=op("h3_quanta2a_ops::post_a2a_unpack_k_pack_uneven").pos({pool_[2+i],chunks[i],sp,vector_blocks_});
            auto kh=kp[0].toTensor(),ks=kp[1].toTensor();
            auto qc=qi.slice(1,off,off+chunks[i]),vc=vh.slice(1,off,off+chunks[i]);
            auto qsc=qs.slice(1,off,off+chunks[i]);
            int64_t keys=real;
            if(!i8 && padded-real>=256) {
                int64_t tail=((real+255)/256)*256;
                ks=ks.slice(-1,0,tail/128).contiguous();kh=kh.slice(2,0,tail).contiguous();vc=vc.slice(2,0,tail).contiguous();
            }
            auto gain=op("vc_laser_gain_head_cache::build_gains").pos({qsc,ks,1.0/std::sqrt(128.0)});
            auto coeff=gain[0].toTensor(),rf=gain[1].toTensor();
            if(i8){rf.reshape({-1}).slice(0,1,3).copy_(magic_[p7?1:0]);keys=kv-real>=256?kv:real;}
            auto raw=op("vc_laser_quant_pv_runtime_cores::la").pos({qc,kh,vc,coeff,rf,1.0/std::sqrt(128.0),keys,true});
            os[i]=op("h3_quanta2a_ops::finalnorm_o_send").pos({raw[0],raw[1],int64_t(8),sq,vector_blocks_})[0].toTensor();
            wo[i]=asynchronous(pool_[5+i],os[i],i<2);off+=chunks[i];
        }
        wo[0]->wait();wo[1]->wait();
        auto merged=op("h3_quanta2a_ops::sp8_merge_quant_split3").pos({pool_[5],pool_[6],pool_[7],vector_blocks_});
        return project(3,merged[0].toTensor(),merged[1].toTensor(),1,sq);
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

    void configure(int64_t mode,int64_t blocks,std::vector<Tensor> pool,std::vector<Tensor> magic) {
        TORCH_CHECK(mode_==0 && (mode==1 || mode==2) && blocks>0 && blocks<=64,"Invalid platform configuration");
        if (mode==2) {
            TORCH_CHECK(pool.size()==8 && magic.size()==2, "Invalid B3 receive pool");
            for (const auto& t : pool)
                TORCH_CHECK(t.dim()==4 && t.device()==comm_.device() && t.is_contiguous() &&
                            t.size(0)==8 && t.size(3)==128, "Invalid B3 buffer");
            for (int i=0; i<3; ++i)
                TORCH_CHECK(pool[2+i].size(1)==pool[5+i].size(1) &&
                            pool[2+i].size(2)==pool[1].size(2) &&
                            pool[5+i].size(2)==pool[0].size(2), "B3 chunk length mismatch");
            for (const auto& m : magic)
                TORCH_CHECK(m.device()==comm_.device() && m.scalar_type()==at::kFloat &&
                            m.numel()==2, "Invalid INT8-PV metadata");
        }
        mode_=mode;vector_blocks_=blocks;pool_=std::move(pool);magic_=std::move(magic);
    }
    void select_gemm(int64_t mask) {
        TORCH_CHECK(mode_==2 && mask>=0 && mask<=15 && calls_==0, "Configure GEMM once, before running");
        gemm_mask_=mask;
    }
    void select_vq_stream(int64_t id, int64_t device, bool unpack) {
        TORCH_CHECK(mode_==2 && calls_==0 && !vq_stream_ && device==comm_.device_index(),
                    "VQ overlap requires an unused B3 layer and its own device");
        vq_stream_ = c10_npu::NPUStream::unpack3(id, device, c10::DeviceType::PrivateUse1);
        unpack_on_vq_=unpack;
    }
    void select_phaa(int64_t leading_heads, bool fuse_norm1) {
        TORCH_CHECK(mode_==1 && calls_==0 && leading_heads>=4 && leading_heads<=6,
                    "B1 requires a nonempty PHAA2 partition");
        leading_heads_=leading_heads;
        fuse_norm1_=fuse_norm1;
    }
    std::array<int64_t,4> fast_counts() const {return fast_counts_;}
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
        TORCH_CHECK(mode_==1, "B1 execution requires PHAA2");
        Tensor qi, qs;
        if (fuse_norm1_) {
            auto pair = norm_affine(x, tables, indices, false);
            qi = pair[0].toTensor();
            qs = pair[1].toTensor();
        } else {
            std::tie(qi, qs) = quantize(affine(norm(x, 0), 0, 1));
        }
        auto branch = project(3,early_value(qi,qs,cos,sin,x.size(1),pad));
        auto residual = fused_gate(x,branch,tables[2],indices);
        auto nq = op("h3_phaa_nq2_cached::fused").pos(
            {residual,norms_[1],tables[4],tables[3],indices,eps_[1],vector_blocks_});
        branch = fused_ffn(nq[0].toTensor(),nq[1].toTensor(),x.size(1),false);
        ++calls_;
        return fused_gate(residual,branch,tables[5],indices);
    }
    // All 50 prepared blocks are owned by the calling plan. All bridge arguments
    // remain live for this call, with borrowed device storage recorded on use.
    static Tensor forward_stack(const std::vector<H3BlockExecutor*>& layers,
            const Tensor& input, const std::vector<std::vector<Tensor>>& tables,
            const Tensor& idx, const Tensor& cos, const Tensor& sin, int64_t pad, int64_t step) {
        TORCH_CHECK(layers.size() == 50 && tables.size() == layers.size(), "Expected 50 H3 layers");
        TORCH_CHECK(layers.front(), "Empty native layer");
        auto& first = *layers.front();
        std::lock_guard<std::recursive_mutex> lock(first.mutex_);
        at::NoGradGuard ng;
        c10::OptionalDeviceGuard guard(input.device());
        TORCH_CHECK(input.device() == first.comm_.device() && input.scalar_type() == at::kBFloat16 &&
                    input.dim() == 3 && input.size(0) == 1 && input.size(2) == 5376, "H3 input");
        const auto sq = input.size(1);
        TORCH_CHECK(idx.scalar_type()==at::kLong && idx.numel()==sq && cos.sizes()==sin.sizes() &&
                    cos.dim()==2 && cos.size(0)==sq && cos.size(1)==96 && pad>=0 && pad<8*sq, "Invalid SP metadata");
        TORCH_CHECK(idx.device()==input.device() && cos.device()==input.device() &&
                    sin.device()==input.device(), "SP input on wrong device");
        for (size_t i=0; i<layers.size(); ++i) {
            TORCH_CHECK(layers[i] && layers[i]->mode_ == first.mode_ && tables[i].size()==6 &&
                        layers[i]->group_==first.group_ && layers[i]->comm_.device()==input.device(), "Mixed plan");
            for (const auto& t : tables[i])
                TORCH_CHECK(t.device()==input.device() && t.scalar_type()==at::kBFloat16 &&
                            t.dim()==2 && t.size(1)==5376, "Expected cached BF16 AdaLN rows");
        }
        auto x = input;
        if (first.mode_ == 1) {
            for (size_t i=0; i<layers.size(); ++i)
                x = layers[i]->run(x, tables[i], idx, cos, sin, pad);
            return x;
        }
        TORCH_CHECK(first.mode_==2 && step>=0 && step<20, "B3 step outside validated schedule");
        auto stream = c10_npu::getCurrentNPUStream(input.device().index());
        for (const auto& t : {input,idx,cos,sin})
            c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(),stream);
        for (const auto& layer : tables)
            for (const auto& t : layer)
                c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(),stream);
        auto init = first.norm_affine(x,tables.front(),idx,true);
        Tensor q = init[0].toTensor(), s = init[1].toTensor();
        for (size_t i=0; i<layers.size(); ++i) {
            // Limit outstanding callback tensors and HCCL inputs for both
            // the caller's primary stream and short-lived consumer streams.
            if (i && i%10==0) stream.synchronize();
            auto& b = *layers[i];
            auto& t = tables[i];
            auto attn = b.pipelined_attention(q,s,cos,sin,sq,pad,step);
            auto r = b.op("h3_quanta2a_ops::f2bc_fast_res").pos(
                {x,attn,t[2],b.norms_[1],t[4],t[3],idx,b.eps_[1],b.vector_blocks_,int64_t(0)});
            auto residual = r[0].toTensor();
            auto branch = b.fused_ffn(r[1].toTensor(),r[2].toTensor(),sq,true);
            ++b.calls_;
            if (i+1==layers.size()) {
                auto y = b.fused_gate(residual,branch,t[5],idx);
                stream.synchronize();
                return y;
            }
            auto& next = *layers[i+1];
            auto& nt = tables[i+1];
            auto z = next.op("h3_quanta2a_ops::f2bc_fast_res").pos(
                {residual,branch,t[5],next.norms_[0],nt[1],nt[0],idx,next.eps_[0],next.vector_blocks_,int64_t(0)});
            x=z[0].toTensor(); q=z[1].toTensor(); s=z[2].toTensor();
        }
        TORCH_CHECK(false, "empty H3 chain");
    }

    uint64_t calls() const { return calls_.load(); }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_stack",&H3BlockExecutor::forward_stack,py::call_guard<py::gil_scoped_release>());
    py::class_<H3BlockExecutor>(m,"H3BlockExecutor")
        .def(py::init<std::vector<Tensor>,std::vector<Tensor>,std::vector<std::optional<Tensor>>,
             std::vector<Tensor>,std::vector<double>,c10::intrusive_ptr<c10d::ProcessGroup>,int64_t,int64_t>())
        .def("configure",&H3BlockExecutor::configure)
        .def("select_gemm",&H3BlockExecutor::select_gemm)
        .def("select_vq_stream",&H3BlockExecutor::select_vq_stream)
        .def("select_phaa",&H3BlockExecutor::select_phaa)
        .def_property_readonly("fast_counts",&H3BlockExecutor::fast_counts)
        .def_property_readonly("calls",&H3BlockExecutor::calls);
}
