"""Prepare a SIMNRA comparison file and proton stopping tables."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import pythoncom
import win32com.client


def rutherford_only(path):
    for _, (prefix, uri) in ET.iterparse(path, events=("start-ns",)):
        if not (prefix.startswith("ns") and prefix[2:].isdigit()):
            ET.register_namespace(prefix, uri)
    tree = ET.parse(path)
    for sections in tree.iterfind(".//{*}physics/{*}crosssections"):
        for section in list(sections):
            sections.remove(section)
    defaults = tree.findall(".//{*}crosssectiondefault/{*}Rutherford")
    if not defaults:
        raise RuntimeError("Missing Rutherford default in saved SIMNRA reference")
    for default in defaults:
        default.text = "true"
    tree.write(path, encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--sample", choices=("copper", "nmc"), default="copper")
    parser.add_argument("--vary-composition", action="store_true",
                        help="vary Ni and Co fractions across the NMC batch")
    arguments = parser.parse_args()
    if arguments.vary_composition and arguments.sample != "nmc":
        parser.error("--vary-composition requires --sample nmc")
    benchmark = arguments.benchmark.resolve()

    with tempfile.TemporaryDirectory(prefix="ibeamsim-simnra-", ignore_cleanup_errors=True) as directory:
        copied = Path(directory) / "original.xnra"
        shutil.copy2(arguments.reference, copied)
        matched = Path(directory) / "matched.xnra"
        table = Path(directory) / "stopping.txt"
        pythoncom.CoInitialize()
        app = calculation = setup = stopping = cross_sections = None
        try:
            for _ in range(1024):
                app = win32com.client.DispatchEx("SIMNRA.App")
                if not app.OLEUser:
                    app.OLEUser = "iBeamSim benchmark"
                    break
                app = None
            if app is None:
                raise RuntimeError("No unclaimed SIMNRA instance")
            if not app.Open(str(copied), -1):
                raise RuntimeError("SIMNRA could not open the reference")
            calculation = win32com.client.DispatchEx("SIMNRA.Calc")
            setup = win32com.client.DispatchEx("SIMNRA.Setup")
            stopping = win32com.client.DispatchEx("SIMNRA.Stopping")
            cross_sections = win32com.client.DispatchEx("SIMNRA.CrossSec")
            for name, value in {
                "ScreeningModel": 0, "NuclearStoppingModel": 0, "Straggling": False,
                "MultipleScattering": False, "ElementSpectra": False,
            }.items():
                setattr(calculation, name, value)
            setup.PUCalculation = False
            setup.RealTime = 100
            setup.LiveTime = 100
            cross_sections.SelectRutherfordAll()
            if not app.SaveAs(str(matched), 2):
                raise RuntimeError("SIMNRA could not save the comparison file")
            print(f"SIMNRA {app.Version}", flush=True)
            elements = {"Cu": 29} if arguments.sample == "copper" else {
                "Li": 3, "O": 8, "Mn": 25, "Co": 27, "Ni": 28,
            }
            with table.open("w", encoding="ascii") as output:
                for symbol, atomic_number in elements.items():
                    for energy in range(1, 3202, 5):
                        point = stopping.StoppingInElement(1, 1.007825, energy, atomic_number)
                        output.write(f"{symbol} {energy} {point:.17g}\n")
        finally:
            if app is not None:
                app.OLEUser = ""
            cross_sections = stopping = setup = calculation = app = None
            pythoncom.CoUninitialize()
        rutherford_only(matched)
        command = [str(benchmark), str(matched), str(table), arguments.sample]
        if arguments.vary_composition:
            command.append("--vary-composition")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
