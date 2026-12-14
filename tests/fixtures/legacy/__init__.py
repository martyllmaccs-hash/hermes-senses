"""Stand-in for the retired prototype. Only its middleware marker is relevant."""

def passthrough(request, next_call, **kwargs):
    return next_call(request)

setattr(passthrough, "__senses_listen_middleware__", True)

def register(ctx):
    ctx.register_middleware("llm_execution", passthrough)
