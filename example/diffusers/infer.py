from x_diffusers import parse_args

_MAGI2_MODELS = frozenset({"magi-2", "magi-2-482b", "magi2-482b", "magi2_482b"})

if __name__ == "__main__":
    args = parse_args()
    if str(getattr(args, "model", "")).lower() in _MAGI2_MODELS:
        from x_diffusers.adaptor.magi2_482b_adaptor import run_unified_cli

        run_unified_cli(args)
    else:
        from x_diffusers import InferenceManager, init_env

        init_env()
        inference_manager = InferenceManager()
        inference_manager.infer(args)
