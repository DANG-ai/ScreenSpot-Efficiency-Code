def profile(benchmark):
    demo = benchmark == "official_demo"
    return {
        "processor": {
            "min_pixels": 78400 if demo else 3136,
            "max_pixels": 6000000 if demo else 12845056,
            "factor": 28,
        },
        "request_explicit": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 64 if demo else 1024,
        },
        "deployment": {"max_model_len": 20480},
    }
