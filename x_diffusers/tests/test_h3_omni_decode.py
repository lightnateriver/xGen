"""Default isolation, chunk ownership/error propagation and staged GPU decode."""
import ast
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

VAE=Path(__file__).resolve().parents[1]/'x_diffusers/framework/_vendor'
import x_diffusers.framework.vae.minimax_h3 as omni_decoder
from x_diffusers.adaptor.validation import validate_h3_vae
from x_diffusers.framework._vendor.omni_h3.chunked_video import ChunkedVideoMP4Session, quantize_chunk
from x_diffusers.framework._vendor.omni_h3.media_utils import ChunkedMP4Encoder


def load_vae_backend_configurator():
    """Load the actual assembly function without accelerator patch initializers."""
    path = Path(__file__).resolve().parents[1] / 'x_diffusers/adaptor/load_pipe.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    configure = next(node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name == 'configure_h3_vae_backend')
    namespace = {'__package__': 'x_diffusers.adaptor', 'logger': logging.getLogger(__name__)}
    exec(compile(ast.Module(body=[configure], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['configure_h3_vae_backend']


configure_h3_vae_backend = load_vae_backend_configurator()


def pipeline(**overrides):
    return SimpleNamespace(**dict(dict(vae=object(), pixel_mean=(.485,.456,.406),
                                      pixel_std=(.229,.224,.225)), **overrides))


def options(**kw):
    return SimpleNamespace(**dict(dict(model='MiniMax-H3',h3_vae_backend='legacy',h3_vae_model_path=None,
                                      vae_lightning='none',sp=8),**kw))


@pytest.fixture
def vae_checkpoint(tmp_path):
    path = tmp_path / 'vae'
    path.mkdir()
    (path / 'config.json').write_text(json.dumps({
        '_class_name': 'AutoencoderKLMiniMaxH3'
    }))
    return str(path.resolve())


def test_vendored_source_hashes_match_lf_canonical_files():
    import hashlib
    root=VAE/'omni_h3'
    manifest=json.loads((root/'UPSTREAM.json').read_text(encoding='utf-8'))
    for name,entry in manifest['files'].items():
        data=(root/name).read_bytes().replace(b'\r\n',b'\n')
        assert hashlib.sha256(data).hexdigest()==entry['adapted_sha256'],name


def test_legacy_does_not_construct_a_backend(monkeypatch):
    def fail(*a,**kw):raise AssertionError('legacy loaded new checkpoint')
    monkeypatch.setattr(omni_decoder,'H3StreamDecoder',fail)
    pipe=SimpleNamespace()
    validate_h3_vae(options(),'npu')
    configure_h3_vae_backend(pipe,options(),torch.device('cpu'))
    assert not hasattr(pipe,'_h3_vae_decode_backend')


@pytest.mark.parametrize('device_type', ['cuda','npu'])
def test_partition_selects_original_decoder_without_vae_checkpoint(monkeypatch,device_type):
    def fail(*a,**kw):raise AssertionError('Partition constructed tiles decoder')
    monkeypatch.setattr(omni_decoder,'H3StreamDecoder',fail)
    args=options(h3_vae_backend='partition')
    validate_h3_vae(args,device_type)
    pipe=SimpleNamespace()
    configure_h3_vae_backend(pipe,args,torch.device('cpu'))
    assert args.vae_lightning=='decoder' and pipe._h3_vae_backend_name=='partition'
    assert not hasattr(pipe,'_h3_vae_decode_backend')


def test_tiles_npu_options_do_not_construct_cuda_objects(monkeypatch,vae_checkpoint):
    def fail(*a,**kw):raise AssertionError('validation allocated an accelerator object')
    monkeypatch.setattr(torch.cuda,'Stream',fail)
    args=options(h3_vae_backend='tiles',h3_vae_model_path=vae_checkpoint)
    validate_h3_vae(args,'npu')
    assert args.vae_lightning=='none'


@pytest.mark.parametrize('device_type',['cuda','npu'])
@pytest.mark.parametrize('selected',['legacy','partition','tiles'])
def test_all_three_backends_validate_on_both_devices(device_type,selected,vae_checkpoint):
    extra=dict(h3_vae_model_path=vae_checkpoint) if selected=='tiles' else {}
    validate_h3_vae(options(h3_vae_backend=selected,**extra),device_type)


@pytest.mark.parametrize('backend',['cuda','npu'])
@pytest.mark.parametrize('profile',['none','fp8','fp8'])
def test_tiles_backend_reuses_fp16_linear_storage_on_both_devices(monkeypatch,backend,profile,vae_checkpoint):
    captured={}
    def construct(vae,device,**kw):
        captured.update(kw);return SimpleNamespace(vae=vae)
    monkeypatch.setattr(omni_decoder,'H3StreamDecoder',construct)
    args=options(h3_vae_backend='tiles',h3_vae_model_path=vae_checkpoint,
                 matmul_quant=profile)
    configure_h3_vae_backend(pipeline(),args,backend+':0')
    assert captured['fp16_linears'] is True


def test_fp16_storage_preserves_non_linear_parameters():
    from x_diffusers.framework.vae.minimax_h3 import prepare_decoder_linears
    decoder=torch.nn.Sequential(torch.nn.Linear(8,8),torch.nn.LayerNorm(8),torch.nn.Conv1d(8,8,1))
    assert prepare_decoder_linears(decoder)==1
    assert decoder[0].weight.dtype==decoder[0].bias.dtype==torch.float16
    assert decoder[1].weight.dtype==decoder[2].weight.dtype==torch.float32


@pytest.mark.parametrize('old,new', [('legacy','partition'),('partition','legacy')])
def test_resident_service_requires_restart_to_change_partition(old,new):
    from x_diffusers.adaptor.validation import validate_h3_manager as validate_manager
    args=options(h3_vae_backend=new,matmul_quant='none')
    manager=SimpleNamespace(pipe=SimpleNamespace(_h3_vae_backend_name=old))
    with pytest.raises(ValueError,match='Restart the service to change H3 VAE'):
        validate_manager(manager,args,'cuda')


@pytest.mark.parametrize('kw,backend',[
    ({'h3_vae_backend':'tiles'},'cpu'),
    ({'h3_vae_backend':'tiles','h3_vae_model_path':'weights/video_vae'},'cpu'),
    ({'h3_vae_backend':'tiles','h3_vae_model_path':'weights/video_vae','vae_lightning':'decoder'},'cuda'),
    ({'model':'Wan','h3_vae_model_path':'weights/video_vae'},'cuda'),
    ({'h3_vae_backend':'tiles','h3_vae_model_path':'weights/video_vae','vae_matmul_quant':'int8'},'npu'),
])
def test_reject_invalid_combinations(kw,backend):
    with pytest.raises(ValueError):validate_h3_vae(options(**kw),backend)


def test_cpu_chunk_encoder_and_reader_release():
    consumed=[]
    encoder=ChunkedMP4Encoder(width=32,height=32,fps=24,video_codec_options={'preset':'fast','crf':'10'})
    chunk=np.zeros((4,32,32,3),dtype=np.uint8);chunk[...,0]=200
    encoder.push(chunk,on_consumed=lambda:consumed.append(True))
    encoded=encoder.finish()
    assert consumed==[True] and encoder.frame_count==4 and len(encoded)>100
    encoder.abort()


def test_consumer_failure_releases_queued_reader():
    consumed=[]
    encoder=ChunkedMP4Encoder(width=32,height=32,fps=24)
    with pytest.raises(ValueError):
        encoder.push(np.zeros((1,31,32,3),dtype=np.uint8),on_consumed=lambda:consumed.append(True))
    encoder.abort()
    assert consumed==[True]


def test_quantization_matches_native_rounding():
    pixels=torch.tensor([0.,.5,1.]).view(1,3,1,1,1)
    assert quantize_chunk(pixels,(0.,1.)).flatten().tolist()==[0,128,255]


@pytest.mark.parametrize('limit,expected', [(None, 12), (7, 7), (1, 1), (20, 12)])
def test_frame_limit_crosses_chunk_boundaries_without_stopping_producer(limit,expected):
    session=ChunkedVideoMP4Session(value_range=(0.,1.),fps=24,batch_frames=5,
        transfer_slots=0,frame_limit=limit)
    for _ in range(3):
        session.push(torch.zeros(1,3,4,32,32))
    result=session.finish()
    assert session.frame_counts==[expected] and len(result[0])>100


@pytest.mark.parametrize('value',[0,-1,True,1.5])
def test_invalid_frame_limit_fails_before_encoder_start(value):
    with pytest.raises(ValueError,match='frame_limit'):
        ChunkedVideoMP4Session(value_range=(0.,1.),fps=24,frame_limit=value)


def test_decoder_linear_storage_reuses_existing_fp16_policy_only_for_linears():
    from x_diffusers.framework.vae.minimax_h3 import prepare_decoder_linears
    decoder=torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.LayerNorm(4),torch.nn.Linear(4,4))
    assert prepare_decoder_linears(decoder)==2
    assert decoder[0].weight.dtype==decoder[2].weight.dtype==torch.float16
    assert decoder[1].weight.dtype==torch.float32


def test_configure_reuses_installed_backend(monkeypatch,vae_checkpoint):
    existing=SimpleNamespace(vae=object())
    pipe=pipeline(vae=existing.vae,_h3_vae_decode_backend=existing)
    def fail(*a,**kw):raise AssertionError('reloaded resident backend')
    monkeypatch.setattr(omni_decoder,'H3StreamDecoder',fail)
    configure_h3_vae_backend(pipe,options(h3_vae_backend='tiles',h3_vae_model_path=vae_checkpoint),'cuda')
    assert pipe._h3_vae_decode_backend is existing
    other = Path(vae_checkpoint).parent / 'different'
    other.mkdir()
    (other / 'config.json').write_bytes((Path(vae_checkpoint) / 'config.json').read_bytes())
    with pytest.raises(ValueError,match='Restart'):
        configure_h3_vae_backend(pipe,options(h3_vae_backend='tiles',h3_vae_model_path=str(other)),'cuda')


def test_latent_output_bypasses_device_staging():
    backend=object.__new__(omni_decoder.H3StreamDecoder)
    values=SimpleNamespace(output_type='latent',latents=torch.zeros(1,24,4,16,16))
    block=SimpleNamespace(get_block_state=lambda state:values,set_block_state=lambda state,value:None)
    backend.decode_video(block,SimpleNamespace(),{})
    assert values.videos is values.latents


def test_audio_context_cleared_after_video_failure():
    backend=object.__new__(omni_decoder.H3StreamDecoder)
    audio=torch.zeros(1,2,100)
    state={'audio':audio,'sampling_rate':32000}
    def fail(pipe,state):
        assert backend.audio is audio and backend.sample_rate==32000
        raise RuntimeError('video failure')
    block=SimpleNamespace(sub_blocks={'audio':lambda pipe,state:(pipe,state),'video':fail})
    with pytest.raises(RuntimeError,match='video failure'):backend.decode_step(block,SimpleNamespace(),state)
    assert backend.audio is backend.sample_rate is None


@pytest.mark.parametrize('failure',['prepare','onload','stream','decode','device','offload'])
def test_master_restoration_attempted_after_each_staging_failure(monkeypatch,failure):
    from contextlib import nullcontext
    from x_base.utils.infer_info import infer_info
    calls=[]
    def stage(name):
        calls.append(name)
        if name==failure:raise RuntimeError(name+' injected')
        return torch.zeros(1,3,1,4,4)
    backend=object.__new__(omni_decoder.H3StreamDecoder)
    backend.device=torch.device('cpu')
    backend.group=SimpleNamespace(onload_=lambda:stage('onload'),offload_=lambda:stage('offload'),
                                  stream=SimpleNamespace(synchronize=lambda:stage('stream')))
    backend.device_module=SimpleNamespace(synchronize=lambda device:stage('device'))
    backend.stream=SimpleNamespace(decode_dtype=torch.float16,decode_latent=lambda z:stage('decode'))
    values=SimpleNamespace(output_type='np',latents=torch.zeros(1))
    block=SimpleNamespace(get_block_state=lambda s:values,set_block_state=lambda s,v:None)
    pipe=SimpleNamespace(video_processor=SimpleNamespace(postprocess_video=lambda x,**kw:x),
                         _h3_prepare_video_decode=lambda:stage('prepare'))
    monkeypatch.setattr(torch,'autocast',lambda *a,**kw:nullcontext())
    with pytest.raises(RuntimeError,match=failure+' injected'):backend.decode_video(block,pipe,{})
    assert calls.count('offload')==1
    assert calls.count('device')==int(failure in ('device','offload'))
    assert calls[0]=='prepare'
    assert not backend.metrics['success'] and not infer_info._route_b_saved


@pytest.mark.parametrize('decode_fails',[False,True])
def test_encoder_abort_cannot_skip_restoration_or_hide_original_error(monkeypatch,tmp_path,decode_fails):
    from contextlib import nullcontext
    from x_base.utils.infer_info import infer_info
    import x_diffusers.framework._vendor.omni_h3.chunked_video as chunked_video
    calls=[]
    def abort():
        calls.append('abort');raise RuntimeError('abort injected')
    def decode(*a,**kw):
        if decode_fails:raise RuntimeError('decode injected')
        return [b'video']
    session=SimpleNamespace(start=lambda **kw:None,abort=abort,transfer_stats=lambda:None)
    monkeypatch.setattr(chunked_video,'ChunkedVideoMP4Session',lambda **kw:session)
    monkeypatch.setattr(chunked_video,'decode_to_mp4',decode)
    monkeypatch.setattr(torch,'autocast',lambda *a,**kw:nullcontext())
    backend=object.__new__(omni_decoder.H3StreamDecoder)
    backend.device=torch.device('cpu');backend.audio=backend.sample_rate=None
    backend.stream=SimpleNamespace(decode_dtype=torch.float16,chunk_value_range=(0.,1.))
    backend.group=SimpleNamespace(onload_=lambda:None,offload_=lambda:calls.append('offload'),
                                  stream=SimpleNamespace(synchronize=lambda:None))
    backend.device_module=SimpleNamespace(synchronize=lambda device:calls.append('device'))
    infer_info.save_path=str(tmp_path/'video.mp4')
    infer_info.height=infer_info.save_height=32;infer_info.width=infer_info.save_width=32;infer_info.fps=24
    values=SimpleNamespace(output_type='pil',latents=torch.zeros(1))
    block=SimpleNamespace(get_block_state=lambda s:values,set_block_state=lambda s,v:None)
    with pytest.raises(RuntimeError,match='publication failed' if decode_fails else 'abort injected') as exc:
        backend.decode_video(block,SimpleNamespace(),{})
    if decode_fails:assert str(exc.value.__cause__)=='decode injected'
    assert calls==(['abort','offload'] if decode_fails else ['abort','device','offload'])
    assert not backend.metrics['success'] and not infer_info._route_b_saved


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA native checkpoint smoke')
def test_tiles_backend_reuses_cpu_master_and_restores_after_error(tmp_path):
    import os
    checkpoint=os.environ.get('XGEN_TEST_H3_VAE')
    if not checkpoint:pytest.skip('set XGEN_TEST_H3_VAE to a Diffusers VAE component for model smoke')
    from x_base.utils.infer_info import infer_info
    from diffusers import AutoencoderKLMiniMaxH3
    vae=AutoencoderKLMiniMaxH3.from_pretrained(checkpoint,torch_dtype=torch.float32)
    backend=omni_decoder.H3StreamDecoder(vae,'cuda:0',pixel_mean=(.485,.456,.406),pixel_std=(.229,.224,.225))
    identity=[(id(p),p.data_ptr()) for p in backend.vae.decoder.parameters()]
    infer_info.height=infer_info.save_height=256
    infer_info.width=infer_info.save_width=256
    infer_info.fps=24
    values=SimpleNamespace(output_type='pil',latents=torch.zeros(1,24,4,16,16,device='cuda'))
    block=SimpleNamespace(get_block_state=lambda state:values,set_block_state=lambda state,block_state:None)
    pipe=SimpleNamespace()
    for i in range(2):
        infer_info.save_path=str(tmp_path/f'video-{i}.mp4')
        backend.decode_video(block,pipe,{})
        assert Path(infer_info.save_path).stat().st_size>100 and infer_info._route_b_saved
        assert all(p.device.type=='cpu' for p in backend.vae.decoder.parameters())
        assert identity==[(id(p),p.data_ptr()) for p in backend.vae.decoder.parameters()]
    values.latents=values.latents.expand(2,-1,-1,-1,-1)
    with pytest.raises(ValueError,match='one video'):backend.decode_video(block,pipe,{})
    assert not infer_info._route_b_saved
    assert identity==[(id(p),p.data_ptr()) for p in backend.vae.decoder.parameters()]
