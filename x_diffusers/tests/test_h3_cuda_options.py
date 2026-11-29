"""Preset expansion, explicit off switches and immutable resident configuration."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from x_diffusers.adaptor import validation as options
from x_diffusers.adaptor import validation as precision



from x_diffusers.adaptor import config as _parameter_config
from x_diffusers.framework.h3_config import H3ExecutionOptions

def settings(**overrides):
    return SimpleNamespace(**(dict(model='MiniMax-H3',task_type='ref2va',matmul_quant='fp8',
        dtype='bf16',sp=8,text_encoder_tp=8,atten=None,phaa_num=2,
        h3_cuda_vae_sp=True,h3_cuda_preset='sage-fp8-full-parallel',h3_vae_backend='legacy') | overrides))


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    import os
    with patch.dict(os.environ):
        for key in ('XGEN_PHAA_FP8','XGEN_PHAA_FP8_MIXED_STRIDES','XGEN_PHAA_FP8_ALIGN16'):
            os.environ.pop(key,None)
        yield


def test_preset_only_controls_operator_precision_transport_and_memory():
    args=settings(); options.resolve_h3_options(args,'cuda')
    assert args.h3_cuda_phaa_fp8 and args.h3_cuda_phaa_direct_pack
    assert (args.atten,H3ExecutionOptions(backend='cuda',matmul_quant=args.matmul_quant).input_refiner_ffn)==('sage','fp8')
    assert not set(vars(args)).intersection(_parameter_config.H3_RETIRED_OPTIONS)
    off={key:False for key in _parameter_config.H3_CUDA_BOOL_OPTIONS}
    args=settings(**off,atten='none',matmul_quant='none')
    options.resolve_h3_options(args,'cuda')
    assert not any(getattr(args,k) for k in _parameter_config.H3_CUDA_BOOL_OPTIONS)
    assert not hasattr(args,'h3_cuda_input_refiner_ffn')
    assert not hasattr(args,'h3_cuda_input_refiner_attention')


@pytest.mark.parametrize('task', ['t2va', 'fl2va', 'ref2va'])
def test_default_cuda_full_preset_enables_peer_alignment(task):
    import os
    args=settings(task_type=task,matmul_quant=None,h3_cuda_preset=None)
    options.resolve_h3_options(args,'cuda')
    assert args.h3_cuda_preset=='sage-fp8-full-parallel'
    assert args._h3_cuda_env_updates['XGEN_PHAA_FP8_ALIGN16']=='1'
    assert 'XGEN_PHAA_FP8_ALIGN16' not in os.environ
    options.commit_h3_environment(args)
    assert os.environ['XGEN_PHAA_FP8_ALIGN16']=='1'


def test_full_preset_respects_explicit_alignment_rollback(monkeypatch):
    monkeypatch.setenv('XGEN_PHAA_FP8_ALIGN16','0')
    args=settings()
    options.resolve_h3_options(args,'cuda')
    assert args._h3_cuda_env_updates['XGEN_PHAA_FP8_ALIGN16']=='0'


@pytest.mark.parametrize('backend,profile', [('cuda','fp8'), ('npu','none')])
def test_other_recipes_do_not_default_to_peer_alignment(backend,profile):
    args=settings(h3_cuda_preset=None,matmul_quant=profile)
    options.resolve_h3_options(args,backend)
    assert 'XGEN_PHAA_FP8_ALIGN16' not in args._h3_cuda_env_updates


@pytest.mark.parametrize('attention',['none','cudnn','sage'])
@pytest.mark.parametrize('quant,ffn',[('none','bf16'),('fp8','fp8')])
def test_attention_and_model_quantization_are_independent_and_idempotent(attention,quant,ffn):
    args=settings(atten=attention,matmul_quant=quant)
    precision.resolve_h3_quantization(args,'cuda'); before=options.h3_startup_key(args)
    precision.resolve_h3_quantization(args,'cuda'); assert options.h3_startup_key(args)==before
    assert (args.atten,H3ExecutionOptions(backend='cuda',matmul_quant=args.matmul_quant).input_refiner_ffn)==(attention,ffn)


@pytest.mark.parametrize('backend,model,task', [('npu','MiniMax-H3','ref2va'),('cuda','Wan2.2-T2V-A14B','t2v'),('npu','Wan2.2-T2V-A14B','t2v')])
def test_old_default_does_not_install_new_features(backend,model,task):
    args=settings(model=model,task_type=task,h3_cuda_preset=None,matmul_quant=None)
    assert precision.resolve_h3_quantization(args,backend)=='none'
    assert not hasattr(args,'h3_cuda_input_refiner_ffn')
    assert not hasattr(args,'h3_cuda_input_refiner_attention')
    assert not any(getattr(args,k) for k in _parameter_config.H3_CUDA_BOOL_OPTIONS)


def test_parser_preserves_explicit_transport_false_and_no_quantization():
    merged=_parameter_config.parse_args(argv=['--model','MiniMax-H3','--task_type','ref2va',
        '--h3_cuda_preset','sage-fp8-full-parallel','--no-h3_cuda_phaa_fp8',
        '--no-h3_cuda_phaa_direct_pack','--matmul_quant','none'],bootstrap_environment=False)
    options.resolve_h3_options(merged,'cuda')
    assert not merged.h3_cuda_phaa_fp8 and not merged.h3_cuda_phaa_direct_pack
    assert merged.matmul_quant=='none'
    assert H3ExecutionOptions(backend='cuda',matmul_quant=merged.matmul_quant).input_refiner_ffn=='bf16'


@pytest.mark.parametrize('values',[
    dict(h3_cuda_dit_residency='resident',h3_cuda_conditioning_offload=True),
    dict(h3_cuda_phaa_fp8=False,h3_cuda_phaa_direct_pack=True),
    dict(h3_parallel_mode='tp_cp_shared',h3_cuda_phaa_direct_pack=True),
    dict(h3_cp_comm='bf16',h3_parallel_mode='tp_cp',h3_cuda_phaa_fp8=True),
    dict(h3_cuda_conditioning_offload=1),dict(h3_cuda_reference_offload='false'),
])
def test_invalid_combinations_do_not_mutate_environment(values):
    import os
    before=dict(os.environ)
    with pytest.raises(ValueError): options.resolve_h3_options(settings(**values),'cuda')
    assert dict(os.environ)==before


@pytest.mark.parametrize('residency',['resident','conditioning','reference'])
def test_residency_modes_are_exclusive(residency):
    args=settings(h3_cuda_dit_residency=residency); options.resolve_h3_options(args,'cuda')
    assert args.h3_cuda_conditioning_offload==(residency!='resident')
    assert args.h3_cuda_reference_offload==(residency=='reference')


def test_all_startup_switches_cannot_change_after_loading_but_inputs_can():
    args=settings(h3_cuda_adaln_mode='owner'); manager=SimpleNamespace(pipe=None)
    with patch.object(torch.distributed,'is_initialized',return_value=True),patch.object(torch.distributed,'get_world_size',return_value=8):
        precision.validate_h3_manager(manager,args,'cuda'); manager.pipe=object()
        per_request=deepcopy(args);per_request.frames=243;per_request.prompt='another prompt';per_request.reference_paths=['other.png']
        precision.validate_h3_manager(manager,per_request,'cuda')
        for key in _parameter_config.H3_CUDA_BOOL_OPTIONS:
            requested=deepcopy(args);setattr(requested,key,not getattr(args,key))
            with pytest.raises(ValueError): precision.validate_h3_manager(manager,requested,'cuda')
        requested=deepcopy(args);requested.matmul_quant='none';requested.h3_cuda_adaln_mode='auto'
        with pytest.raises(ValueError,match='Restart.*matmul_quant'):
            precision.validate_h3_manager(manager,requested,'cuda')


def test_alias_canonicalized_and_transport_independent():
    args=settings(h3_cuda_preset=None,h3_cuda_linear_tp=2,h3_tp_comm='fp8',h3_cp_comm='bf16')
    options.resolve_h3_options(args,'cuda')
    assert (args.h3_parallel_mode,args.h3_dit_tp,args.h3_cuda_linear_tp)==('tp_sp',2,1)
    assert not args.h3_cuda_phaa_fp8


def test_resolver_does_not_serialize_equivalent_implementation_switches():
    args=settings(h3_cuda_preset=None)
    options.resolve_h3_options(args,'cuda')
    assert not set(vars(args)).intersection(_parameter_config.H3_RETIRED_OPTIONS)


def test_real_offline_parser_bootstraps_preset_without_device_allocation(monkeypatch):
    import os,sys,torch
    from x_diffusers.adaptor.config import parse_args
    monkeypatch.setitem(sys.modules,'x_base.device',SimpleNamespace(device_type=lambda:'cuda'))
    monkeypatch.setattr(torch.cuda,'init',lambda:pytest.fail('Parsing allocated a CUDA context'))
    monkeypatch.setattr(sys,'argv',['infer.py','--model','MiniMax-H3','--task_type','ref2va',
        '--sp','8','--text_encoder_tp','8','--h3_cuda_preset','sage-fp8-full-parallel',
        '--matmul_quant','none'])
    args=parse_args()
    assert args.matmul_quant=='none'
    assert args.atten=='sage'
    from x_diffusers.adaptor.validation import resolve_vae_backend
    assert resolve_vae_backend(args)=='tiles'
    assert not hasattr(args,'h3_cuda_input_refiner_ffn')
    assert os.environ['XGEN_PHAA_FP8']==os.environ['XGEN_PHAA_FP8_MIXED_STRIDES']=='1'


@pytest.mark.parametrize('causal,masked,scale', [(False, True, 0.25), (True, False, 0.5), (False, False, None)])
def test_dense_kernel_forwards_sdpa_semantics_on_real_cpu_tensors(monkeypatch,causal,masked,scale):
    from contextlib import nullcontext
    import importlib.util
    from pathlib import Path

    path=Path(__file__).resolve().parents[2]/'x_base/x_base/operator/h3_dense_cuda.py'
    spec=importlib.util.spec_from_file_location('h3_dense_cuda_cpu_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    selected=[]
    monkeypatch.setattr(module,'sdpa_kernel',lambda backend: (selected.append(backend),nullcontext())[1])
    q=torch.arange(32,dtype=torch.float32).reshape(1,2,4,4)/32
    k=q.flip(-2);v=q.square()
    mask=torch.ones(4,4,dtype=torch.bool).tril() if masked else None
    actual=module.H3DenseCUDA()(q,k,v,attn_mask=mask,is_causal=causal,scale=scale)
    expected=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal,scale=scale)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert selected==[torch.nn.attention.SDPBackend.CUDNN_ATTENTION]


@pytest.mark.parametrize('backend,model',[('cuda','Wan2.2-T2V-A14B'),('npu','Wan2.2-T2V-A14B')])
def test_legacy_non_fp8_manager_keeps_original_model_rebuild_contract(backend,model):
    manager=SimpleNamespace(pipe=object())
    with patch.object(torch.distributed,'is_initialized',return_value=False):
        for weights in ('weights/original','weights/another'):
            args=settings(model=model,task_type='t2va' if model=='MiniMax-H3' else 't2v',
                h3_cuda_preset=None,matmul_quant=None,pretrained_model_name_or_path=weights)
            assert precision.resolve_h3_quantization(args,backend)=='none'
            precision.validate_h3_manager(manager,args,backend)
            assert not hasattr(manager,'_h3_cuda_options_key')


@pytest.mark.parametrize('backend',['cuda','npu'])
def test_non_h3_unspecified_decoder_preserves_resident_service(backend):
    manager=SimpleNamespace(pipe=object())
    args=settings(model='Wan2.2-T2V-A14B',task_type='t2v',h3_cuda_preset=None,
                  matmul_quant=None,h3_vae_backend=None,vae_lightning='encoder_and_decoder')
    precision.validate_h3_manager(manager,args,backend)
    assert args.h3_vae_backend=='legacy' and args.vae_lightning=='encoder_and_decoder'
