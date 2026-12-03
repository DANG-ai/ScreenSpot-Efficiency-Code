def profile(benchmark):
    return {
        "processor": {"min_pixels": 3136, "max_pixels": 12845056, "factor": 28},
        "request_explicit": {"temperature": 0, "max_tokens": 512},
        "deployment": {"max_model_len": 128000 if benchmark == "sseb" else 20480},
    }
