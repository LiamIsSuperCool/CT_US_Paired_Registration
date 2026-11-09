from pathlib import Path

def discover_pairs(trusted_dataset: Path) -> list[dict]:
    # Locate the CT and ultrasound image folder
    trusted_dataset = Path(trusted_dataset)

    ct_dir = trusted_dataset / "CT_DATA" / "CT_images"
    us_dir = trusted_dataset / "US_DATA" / "US_images"

    for folder in (ct_dir, us_dir):
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing a dataset folder at location: {folder}")

    ct_files = sorted(ct_dir.glob("*.nii.gz"))
    us_files = sorted(us_dir.glob("*.nii.gz"))

    # Verify the expected number of images
    if len(ct_files) != 48:
        raise ValueError(f"Expected 48 CT images, found {len(ct_files)}")

    if len(us_files) != 59:
        raise ValueError(f"Expected 59 US images, found {len(us_files)}")

    ct_by_patient = {}

    for ct_file in ct_files:
        if not ct_file.name.endswith("_imgCT.nii.gz"):
            raise ValueError(f"Unexpected CT filename: {ct_file.name}")

        patient_id = ct_file.name.removesuffix("_imgCT.nii.gz")

        if len(patient_id) != 3 or not patient_id.isdigit():
            raise ValueError(f"Invalid CT patient ID: {ct_file.name}")

        if patient_id in ct_by_patient:
            raise ValueError(f"Duplicate CT patient ID: {patient_id}")

        ct_by_patient[patient_id] = ct_file

    # Begin the matching process
    pairs = []
    seen_kidneys = set()

    for us_file in us_files:
        if not us_file.name.endswith("_imgUS.nii.gz"):
            raise ValueError(f"Unexpected US filename: {us_file.name}")

        kidney_id = us_file.name.removesuffix("_imgUS.nii.gz")

        if (len(kidney_id) != 4 or not kidney_id[:3].isdigit() or kidney_id[3] not in ("L", "R")):
            raise ValueError(f"Invalid US kidney ID: {us_file.name}")

        if kidney_id in seen_kidneys:
            raise ValueError(f"Duplicate US kidney ID: {kidney_id}")

        seen_kidneys.add(kidney_id)

        patient_id = kidney_id[:3]
        side = kidney_id[3]

        if patient_id not in ct_by_patient:
            raise FileNotFoundError(f"No matching CT for {us_file.name}")

        pairs.append({
            "patient_id": patient_id,
            "kidney_side": side,
            "ct_path": ct_by_patient[patient_id],
            "us_path": us_file,
        })
    
    return pairs