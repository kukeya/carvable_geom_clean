def seed(context, mesh):
    with context.profile.segment('seed_build_s'):
        return context.initialize_geometry(mesh)
