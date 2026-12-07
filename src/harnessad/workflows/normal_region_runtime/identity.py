from harnessad.core.common import digest

MODE = 'normal_region_loso_v1'
SOURCE_FIELDS = ('trained_sources', 'selection_sources', 'reference_sources')

def identified(value):
    return dict(value, identity=digest(value))

def checked(value):
    pass
    return value
