import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from profile_loader import select_profile_set
from resolve_profiles import resolve_profile_set


class N200ProfileTest(TestCase):
    def test_selects_n200_for_each_nozzle_and_support_mode(self):
        source = Path(__file__).parent / "orca-profiles"
        for nozzle, layer_height in (("0.4", "0.2"), ("0.6", "0.3")):
            for mode in ("none", "breakaway", "hips", "soluble"):
                with self.subTest(nozzle=nozzle, support=mode), TemporaryDirectory() as directory:
                    selected = select_profile_set("abs", mode, nozzle)
                    output = resolve_profile_set(
                        machine_name=selected["machine"],
                        process_name=selected["process"],
                        filament_name=selected["filament"],
                        support_material_type=mode,
                        dual_model_profile=selected["dual_model_profile"],
                        support_filament_name=selected["support_filament"],
                        user_base=source,
                        resources_base=Path(directory),
                        out_base=Path(directory),
                    )
                    printer = json.loads((output / "printer.json").read_bytes())
                    process = json.loads((output / "process.json").read_bytes())
                    self.assertEqual(printer["name"], f"N200_{nozzle}_nozzle")
                    self.assertEqual(printer["nozzle_diameter"], [nozzle, nozzle])
                    self.assertEqual(printer["printable_area"], ["0x45", "800x45", "800x545", "0x545"])
                    self.assertEqual(printer["printable_height"], "500")
                    self.assertEqual(process["layer_height"], layer_height)
                    self.assertEqual(process["enable_support"], "0" if mode == "none" else "1")
                    self.assertEqual(process["support_filament"], "2" if mode in {"hips", "soluble"} else "0")
