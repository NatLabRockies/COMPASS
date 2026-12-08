"""COMPASS Groundwater plugin"""

import importlib.resources

from compass.plugin import create_schema_based_one_shot_extraction_plugin


COMPASSGroundwaterExtractor = (
    create_schema_based_one_shot_extraction_plugin(
        importlib.resources.files("compass.extraction.groundwater")
        / "plugin_config.yaml",
        tech="groundwater",
    )
)
