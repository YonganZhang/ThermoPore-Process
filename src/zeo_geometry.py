"""Zeo++ geometry subprocess. The parent supplies a normalized, expanded P1 CIF."""
import json
import sys
from pathlib import Path


def measure(cif):
    from pyzeo.netstorage import AtomNetwork
    from pyzeo.area_volume import surface_area, volume

    net = AtomNetwork.read_from_CIF(str(cif))
    net.calculate_free_sphere_parameters("diameters.res")
    lcd, pld, _ = map(float, Path("diameters.res").read_text().split()[-3:])

    def number(raw, key):
        return float(raw.decode().split(key + ":", 1)[1].split()[0])

    area = surface_area(net, 1.86, 1.86, 2000)
    void = volume(net, 0., 0., 100000)
    return dict(pld=pld, lcd=lcd, void_fraction=number(void, "AV_Volume_fraction"),
                surface_area_m2g=number(area, "ASA_m^2/g"),
                surface_area_m2cm3=number(area, "ASA_m^2/cm^3"),
                zeo_density=number(area, "Density"))


if __name__ == "__main__":
    Path("geometry.json").write_text(json.dumps(measure(sys.argv[1]), allow_nan=False))
