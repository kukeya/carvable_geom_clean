def acceptance(context, verify, *args, **kwargs):
    with context.profile.segment('acceptance_s'):
        return verify(*args, **kwargs)
