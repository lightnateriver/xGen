from x_diffusers import parse_args
from x_diffusers.adaptor.magi2_482b_adaptor import is_magi2_482b_model

if __name__ == "__main__":
    args = parse_args()
    if is_magi2_482b_model(args.model):
        from x_diffusers.adaptor.magi2_482b_adaptor import run_unified_cli

        run_unified_cli(args)
    else:
        from x_diffusers import init_env, InferenceManager

        init_env()
        inference_manager = InferenceManager()
        inference_manager.infer(args)
