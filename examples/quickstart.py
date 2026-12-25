"""Minimal quickstart demonstrating RELLIS-3D calibration, ontology, and sequence loading."""

from rellis3d_devkit import Calibration, Ontology, list_packages, list_sequences


def main() -> None:
    print("RELLIS-3D Sequences:")
    for seq in list_sequences():
        print(f"  {seq.name} ({seq.recording_date}, {seq.site}): {seq.lidar_scans} scans, {seq.annotated_2d_frames} 2D/depth frames")

    calib = Calibration.for_sequence("00000")
    T_pylon_os1 = calib.get_transform("pylon_camera", "os1_lidar")
    print("\n2026-12-24c T_pylon_os1 (sequence 00000):\n", T_pylon_os1.round(4))
    print("Nerian stereo fB (px*m):", round(calib.stereo.fB_px_m, 3))

    ont = Ontology.load()
    print(f"\nOntology ({ont.name}, {ont.num_classes} classes):", ont.class_names)
    print(f"Registered Hugging Face packages: {len(list_packages())}")


if __name__ == "__main__":
    main()
