def acceptance(context, verify, *args, **kwargs):
    with context.profile.stage('T_internal_verify'):
        return verify(*args, **kwargs)
