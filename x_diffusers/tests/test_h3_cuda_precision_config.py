"""The new recipe is opt-in and validates before reading model weights."""
from importlib import import_module
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import diffusers.hooks
import inspect
from unittest.mock import Mock
import sys

from x_diffusers.framework.h3_config import H3ExecutionOptions
from x_diffusers.framework.pipeline.minimax_h3 import prepare_vaes
from x_diffusers.framework.vae.minimax_h3 import offload_audio

ROOT=Path(__file__).resolve().parents[1]/'x_diffusers/adaptor'
spec=importlib.util.spec_from_file_location('cuda_precision_config',ROOT/'validation.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture(autouse=True)
def isolate_chunk_installer():
    vae = import_module('x_diffusers.framework.vae.minimax_h3')
    with (patch.object(module, '__package__', 'x_diffusers.adaptor'),
          patch.object(vae, 'install_cpu_decode_chunks', lambda vae: None),
          patch.object(vae, 'install_staged_decoder', lambda *args: None)):
        yield


def settings(**values):
    base=dict(matmul_quant='fp8',model='MiniMax-H3',dtype='bf16',task_type='t2va',
              sp=8,text_encoder_tp=8,atten='none',phaa_num=2,h3_cuda_vae_sp=True,
              h3_vae_backend='legacy')
    return SimpleNamespace(**(base|values))


def test_legacy_validation_does_nothing():
    module.validate_h3_quantization(SimpleNamespace(),'npu')


@pytest.mark.parametrize('task,profile',[('t2va','auto'),('fl2va','auto'),('ref2va','fp8')])
def test_recommended_cuda_tasks_default_to_tiles(task,profile):
    args=settings(task_type=task,matmul_quant=profile,h3_vae_backend=None)
    module.resolve_h3_quantization(args,'cuda')
    assert args.h3_vae_backend=='tiles'
    assert module.resolve_h3_quantization(args,'cuda')==args.matmul_quant


def test_condition_precompute_is_a_component_default_and_old_switch_is_rejected():
    with pytest.raises(ValueError,match='removed options'):
        module.resolve_h3_quantization(settings(h3_cuda_precompute_conditioning=True),'cuda')
    from x_diffusers.adaptor.config import parse_args
    assert not hasattr(parse_args(argv=[],bootstrap_environment=False),'h3_cuda_precompute_conditioning')


def test_input_refiner_operator_choices_replace_the_old_profile():
    for attention,ffn in (('none','bf16'),('cudnn','bf16'),('cudnn','fp8')):
        value=settings(atten=attention)
        assert module.resolve_h3_quantization(value,'cuda')=='fp8'
    with pytest.raises(ValueError,match='removed options'):
        module.resolve_h3_quantization(settings(h3_cuda_input_refiner='cudnn-sp-fp8'),'cuda')


def test_input_refiner_operators_are_immutable_on_a_resident_manager():
    args=settings(h3_cuda_adaln_mode='owner');manager=SimpleNamespace(pipe=None)
    with patch.object(module,'validate_h3_quantization'):
        module.validate_h3_manager(manager,args,'cuda');manager.pipe=SimpleNamespace()
        changed=settings(**(vars(args)|{'atten':'cudnn'}))
        with pytest.raises(ValueError,match='Restart'):
            module.validate_h3_manager(manager,changed,'cuda')


def test_input_refiner_parser_only_exposes_operator_choices():
    from x_diffusers.adaptor.config import parse_args
    args=parse_args(argv=[],bootstrap_environment=False)
    assert not hasattr(args,'h3_cuda_input_refiner')
    assert not hasattr(args,'h3_cuda_input_refiner_sp')
    assert not hasattr(args,'h3_cuda_input_refiner_attention')
    assert not hasattr(args,'h3_cuda_input_refiner_ffn')


@pytest.mark.parametrize('chunk',[-1,True,127,129,32769,65536])
def test_refiner_ff_chunk_invalid_values_fail_early(chunk):
    with pytest.raises(ValueError,match='refiner_ff_chunk_size'):
        module.resolve_h3_quantization(settings(task_type='ref2va',h3_cuda_refiner_ff_chunk_size=chunk),'cuda')


def test_refiner_ff_chunk_is_explicit_ref2va_and_resident_immutable():
    assert module.resolve_h3_quantization(settings(matmul_quant=None,task_type='ref2va',h3_cuda_preset='none'),'cuda')=='none'
    for backend,task,profile in [('cuda','t2va','fp8')]:
        with pytest.raises(ValueError,match='refiner_ff_chunk_size requires'):
            module.resolve_h3_quantization(settings(task_type=task,matmul_quant=profile,h3_cuda_refiner_ff_chunk_size=8192),backend)
    args=settings(task_type='ref2va',matmul_quant='fp8',h3_cuda_refiner_ff_chunk_size=8192)
    assert module.resolve_h3_quantization(args,'cuda')=='fp8'
    with pytest.raises(ValueError,match='Restart the service'):
        module.validate_h3_manager(SimpleNamespace(pipe=object()),args,'cuda')


def test_refiner_ff_chunk_parser_default_is_disabled():
    tree=next(node for node in ast.parse((ROOT/'config.py').read_text(encoding='utf-8')).body
              if isinstance(node,ast.FunctionDef) and node.name=='add_minimax_h3_args')
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and n.args and isinstance(n.args[0],ast.Constant) and n.args[0].value=='--h3_cuda_refiner_ff_chunk_size']
    assert len(calls)==1
    assert next(k.value.value for k in calls[0].keywords if k.arg=='default')==0


def test_reference_stage_requires_conditioning_and_restart():
    for backend,task,profile,conditioning in [('cuda','t2va','fp8',True),('cuda','ref2va','fp8',False)]:
        with pytest.raises(ValueError,match='(reference|conditioning)_offload requires'):
            module.resolve_h3_quantization(settings(task_type=task,matmul_quant=profile,h3_cuda_conditioning_offload=conditioning,h3_cuda_reference_offload=True),backend)
    args=settings(task_type='ref2va',matmul_quant='fp8',h3_cuda_conditioning_offload=True,h3_cuda_reference_offload=True)
    assert module.resolve_h3_quantization(args,'cuda')=='fp8'
    with pytest.raises(ValueError,match='Restart the service to change h3_cuda_reference_offload'):
        module.validate_h3_manager(SimpleNamespace(pipe=object()),args,'cuda')


@pytest.mark.parametrize('field,value',[('task_type','unsupported'),('sp',1),('text_encoder_tp',4),('h3_nvfp4_checkpoint','packed'),('h3_refiner',True)])
def test_incompatible_profiles_fail_before_loading(field,value):
    with patch.object(torch.distributed,'is_initialized',return_value=True),patch.object(torch.distributed,'get_world_size',return_value=8),patch.dict(module.os.environ,{'XGEN_PHAA_FP8':'0'}):
        with pytest.raises(ValueError): module.validate_h3_quantization(settings(**{field:value}),'cuda')


def test_released_profile_requires_sp8():
    with patch.object(torch.distributed,'is_initialized',return_value=True),patch.object(torch.distributed,'get_world_size',return_value=4):
        with pytest.raises(ValueError,match='world=SP=text TP=8'):
            module.validate_h3_quantization(settings(sp=4,text_encoder_tp=4),'cuda')


def test_explicit_sage_ref2va_reuses_sp8_profile():
    with patch.object(torch.distributed,'is_initialized',return_value=True),patch.object(torch.distributed,'get_world_size',return_value=8):
        module.validate_h3_quantization(settings(matmul_quant='fp8',task_type='ref2va'),'cuda')
        with pytest.raises(ValueError):
            module.validate_h3_quantization(settings(matmul_quant='fp8',task_type='ref2va'),'npu')


def test_explicit_bf16_attention_ref2va_control_keeps_auto_legacy():
    assert module.resolve_h3_quantization(settings(matmul_quant=None,task_type='ref2va',h3_cuda_preset='none'),'cuda')=='none'
    with patch.object(torch.distributed,'is_initialized',return_value=True),patch.object(torch.distributed,'get_world_size',return_value=8),patch.dict(module.os.environ,{'XGEN_PHAA_FP8':'0'}):
        module.validate_h3_quantization(settings(matmul_quant='fp8',task_type='ref2va'),'cuda')


def test_local_output_switch_is_removed():
    for backend in ('cuda','npu'):
        with pytest.raises(ValueError,match='removed options'):
            module.resolve_h3_quantization(settings(h3_cuda_local_output=True),backend)


def test_local_output_parser_has_no_implementation_switch():
    from x_diffusers.adaptor.config import parse_args
    assert not hasattr(parse_args(argv=[],bootstrap_environment=False),'h3_cuda_local_output')


def test_conditioning_offload_is_only_explicit_ref2va_and_resident_immutable():
    for backend,task,profile in [('cuda','t2va','fp8')]:
        with pytest.raises(ValueError,match='conditioning_offload requires'):
            module.resolve_h3_quantization(settings(h3_cuda_conditioning_offload=True,task_type=task,matmul_quant=profile),backend)
    assert module.resolve_h3_quantization(settings(h3_cuda_conditioning_offload=True,task_type='ref2va',matmul_quant='fp8'),'cuda')=='fp8'
    manager=SimpleNamespace(pipe=object(),_h3_matmul_quant_key='fp8')
    with pytest.raises(ValueError,match='Restart the service'):
        module.validate_h3_manager(manager,settings(h3_cuda_conditioning_offload=True,task_type='ref2va',matmul_quant='fp8'),'cuda')


@pytest.mark.parametrize('backend,model,task,expected',[
    ('npu','MiniMax-H3','t2va','none'), ('npu','MiniMax-H3','ref2va','none'),
    ('cuda','Wan2.2-T2V-A14B','t2v','none'), ('cuda','MiniMax-H3','ref2va','fp8'),
    ('cuda','MiniMax-H3','t2va','fp8'), ('cuda','MiniMax-H3','fl2va','fp8'),
])
def test_hardware_specific_default(backend,model,task,expected):
    args=settings(matmul_quant=None,model=model,task_type=task,phaa_num=0)
    with patch.dict(module.os.environ,{},clear=True):
        before=dict(module.os.environ)
        assert module.resolve_h3_quantization(args,backend)==expected
        if expected=='none':assert dict(module.os.environ)==before
        else:assert args.phaa_num==2 and args.h3_cuda_vae_sp


@pytest.mark.parametrize('name,value',[('h3_nvfp4_checkpoint','packed'),('h3_refiner',True),('atten','sparge'),('adaln_cache_file','table')])
def test_explicit_legacy_recipes_keep_their_route(name,value):
    args=settings(matmul_quant=None,**{name:value})
    assert module.resolve_h3_quantization(args,'cuda')=='none'


def test_explicit_opt_out_and_npu_rejection():
    assert module.resolve_h3_quantization(settings(matmul_quant='none'),'cuda')=='none'
    with pytest.raises(ValueError,match='requires CUDA'):
        module.resolve_h3_quantization(settings(),'npu')


def test_resident_http_profile_cannot_silently_change():
    manager=SimpleNamespace(pipe=object(),_h3_matmul_quant_key='fp8')
    with pytest.raises(ValueError,match='Restart the service'):
        module.validate_h3_manager(manager,settings(matmul_quant='none'),'cuda')


def test_sage_is_explicit_and_keeps_npu_rejected():
    args=settings(matmul_quant='fp8',phaa_num=0)
    assert module.resolve_h3_quantization(args,'cuda')=='fp8'
    assert args.phaa_num==2 and args.h3_cuda_vae_sp
    with pytest.raises(ValueError,match='requires CUDA'):
        module.resolve_h3_quantization(settings(matmul_quant='fp8'),'npu')


def test_matmul_quantization_does_not_select_transport_precision():
    with patch.object(torch.distributed,'is_initialized',return_value=True),patch.object(torch.distributed,'get_world_size',return_value=8),patch.dict(module.os.environ,{'XGEN_PHAA_FP8':'1'}):
        module.validate_h3_quantization(settings(matmul_quant='fp8'),'cuda')
        module.validate_h3_quantization(settings(),'cuda')


def test_resident_sage_profile_cannot_silently_change():
    manager=SimpleNamespace(pipe=object(),_h3_matmul_quant_key='fp8')
    with pytest.raises(ValueError,match='Restart the service'):
        module.validate_h3_manager(manager,settings(),'cuda')


def test_precision_argument_default_is_hardware_auto():
    tree=ast.parse((ROOT/'config.py').read_text(encoding='utf-8'))
    matches=[node for node in ast.walk(tree) if isinstance(node,ast.Call) and node.args and isinstance(node.args[0],ast.Constant) and node.args[0].value=='--matmul_quant']
    assert len(matches)==1
    assert next(value.value.value for value in matches[0].keywords if value.arg=='default')=='auto'


def test_decode_trim_preserves_signature_and_never_moves_dit():
    def decode(latent,return_dict=True): return latent,return_dict
    audio=Mock(decode=decode)
    audio.modules.return_value=[]
    pipe=SimpleNamespace(vae=SimpleNamespace(decode=decode),audio_vae=audio,transformer=Mock())
    args=settings()
    with patch('diffusers.hooks.apply_group_offloading'),patch.object(torch.cuda,'synchronize') as sync,\
            patch.object(torch.cuda,'empty_cache') as reclaim,\
            patch.object(torch.cuda,'memory_reserved',side_effect=[100,40]),\
            patch.object(torch.cuda,'memory_allocated',return_value=10):
        prepare_vaes(pipe,H3ExecutionOptions(matmul_quant=args.matmul_quant),'cuda')
        assert inspect.signature(pipe.vae.decode)==inspect.signature(decode)
        assert pipe.vae.decode(7,return_dict=False)==(7,False)
    sync.assert_called_once();reclaim.assert_called_once()
    pipe.transformer.to.assert_not_called()
    assert pipe._h3_cuda_decode_trim['reserved_before']==100 and pipe._h3_cuda_decode_trim['reserved_after']==40


@pytest.mark.parametrize('fails',(False,True))
def test_audio_moves_whole_module_and_returns_to_cpu(fails):
    def decode(latent,return_dict=True):
        if fails: raise RuntimeError('injected audio failure')
        return latent,return_dict
    audio=Mock(decode=decode)
    audio.modules.return_value=[]
    pipe=SimpleNamespace(vae=Mock(),audio_vae=audio,transformer=Mock())
    with patch('diffusers.hooks.apply_group_offloading') as offload:
        prepare_vaes(pipe,H3ExecutionOptions(matmul_quant='fp8'),'cuda:0')
    assert offload.call_count==1 and offload.call_args.args[0] is pipe.vae
    assert inspect.signature(audio.decode)==inspect.signature(decode)
    audio.to.reset_mock()
    if fails:
        with pytest.raises(RuntimeError,match='injected audio failure'): audio.decode(7)
    else:
        assert audio.decode(7,return_dict=False)==(7,False)
    assert [str(call.args[0]) for call in audio.to.call_args_list]==['cuda:0','cpu']
    pipe.transformer.to.assert_not_called()


def test_audio_offload_ignores_unused_meta_weight_cache():
    child=SimpleNamespace(weight_g=torch.ones(1),weight_v=torch.ones(1),
                          weight=torch.empty(1,device='meta'))
    audio=Mock()
    audio.modules.return_value=[child]
    offload_audio(audio)
    assert child.weight.device.type=='meta'
    audio.to.assert_called_once()


@pytest.mark.skipif(not torch.version.cuda or not torch.cuda.is_available(),reason='CUDA build and device required')
def test_weight_norm_audio_decode_can_be_repeated_without_device_or_cache_leak():
    class Audio(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv=torch.nn.utils.weight_norm(torch.nn.Conv1d(4,8,3,padding=1))
        def decode(self,latent,return_dict=True): return self.conv(latent)
    audio=Audio().eval()
    latent=torch.randn(1,4,16,device='cuda')
    with torch.no_grad():
        reference=audio.cuda().decode(latent).cpu()
        audio.cpu()
        pipe=SimpleNamespace(vae=Mock(),audio_vae=audio)
        with patch('diffusers.hooks.apply_group_offloading'):
            prepare_vaes(pipe,H3ExecutionOptions(matmul_quant='fp8'),torch.device('cuda',torch.cuda.current_device()))
        for _ in range(2):
            output=audio.decode(latent)
            assert torch.equal(output.cpu(),reference)
            assert all(p.device.type=='cpu' and p.dtype==torch.float32 for p in audio.parameters())
            assert audio.conv.weight.device.type=='cpu'
