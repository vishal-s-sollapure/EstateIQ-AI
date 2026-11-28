import os
import zipfile
import hashlib

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
zip_path = os.path.join(repo_root, "estateiq-bengaluru-valuation-v1.0.0.zip")
skill_dir = os.path.join(repo_root, "agensi_skill", "estateiq-bengaluru-valuation")

def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()

expected_zip_hash = "a932baf196fb03735f9bd4b457dd79e09b933ca7c4b069bbec8c44f5b311d50d"
actual_zip_hash = sha256_file(zip_path)

print("=== ZIP CONSISTENCY VERIFICATION ===")
print(f"ZIP Path: {zip_path}")
print(f"Actual ZIP SHA-256:   {actual_zip_hash}")
print(f"Expected ZIP SHA-256: {expected_zip_hash}")
print(f"ZIP Hash Match:       {actual_zip_hash == expected_zip_hash}")

print("\n--- PER-FILE ARCHIVE VERIFICATION ---")
discrepancies = []
with zipfile.ZipFile(zip_path, "r") as z:
    for info in z.infolist():
        archive_name = info.filename
        content = z.read(archive_name)
        file_hash = sha256_bytes(content)
        
        # Corresponding local file
        rel_in_skill = archive_name.replace("estateiq-bengaluru-valuation/", "")
        local_path = os.path.join(skill_dir, rel_in_skill.replace("/", os.sep))
        
        if not os.path.exists(local_path):
            discrepancies.append((archive_name, "Missing on disk", None, file_hash))
            continue
            
        disk_hash = sha256_file(local_path)
        disk_size = os.path.getsize(local_path)
        
        match = (disk_hash == file_hash and disk_size == info.file_size)
        print(f"File: {archive_name}")
        print(f"  Archive Size: {info.file_size} B, Disk Size: {disk_size} B")
        print(f"  Archive Hash: {file_hash}")
        print(f"  Disk Hash:    {disk_hash}")
        print(f"  Match:        {match}")
        
        if not match:
            discrepancies.append((archive_name, "Hash/Size mismatch", disk_hash, file_hash))

print(f"\nTotal Discrepancies Found: {len(discrepancies)}")
if discrepancies:
    for d in discrepancies:
        print("  DISCREPANCY:", d)
else:
    print("ALL FILES IN ZIP ARCHIVE EXACTLY MATCH LOCAL REPOSITORY FILES BYTE-FOR-BYTE!")
