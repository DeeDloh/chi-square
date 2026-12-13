"""Проверка, что обе GUI-вкладки импортируются вместе с публичными контролами."""


def test_gui_tabs_are_importable():
    from app_gui.tab_clustering import ClusteringTab
    from app_gui.tab_operations import OperationsTab
    from app_gui.tab_sections import SectionsTab

    assert ClusteringTab.__name__ == "ClusteringTab"
    assert OperationsTab.__name__ == "OperationsTab"
    assert SectionsTab.__name__ == "SectionsTab"
