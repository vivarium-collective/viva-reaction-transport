def test_package_imports():
    import viva_reaction_transport as vrt
    assert vrt.EPS_CONC == 1e-12
    assert isinstance(vrt.__version__, str)
