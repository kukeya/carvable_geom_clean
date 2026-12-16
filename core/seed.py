def seed(context, mesh):
    with context.profile.stage('T_init'):
        return context.initialize_geometry(mesh)
