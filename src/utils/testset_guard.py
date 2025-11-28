import hashlib
import pathlib

def read_list(path):
    return [ln.strip() for ln in open(path, "r") if ln.strip()]

def sha256_file(path):
    p = pathlib.Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write_test_hash(test_txt="data/splits/test.txt",
                    out_path="data/splits/test.sha256"):
    """Luo/päivittää test.txt:n SHA256-tarkisteen."""
    h = sha256_file(test_txt)
    pathlib.Path(out_path).write_text(h)
    print(f"[INFO] test.sha256 kirjoitettu: {h}")

def verify_test_hash(test_txt="data/splits/test.txt",
                     hash_path="data/splits/test.sha256"):
    """Varmistaa, että test.txt vastaa tallennettua hashia."""
    p = pathlib.Path(hash_path)
    if not p.exists():
        print("[WARN] test.sha256 puuttuu — luo se testijoukon jäädyttämiseksi.")
        return True  # ei kaadeta treeniä, mutta varoitetaan
    current = sha256_file(test_txt)
    expected = p.read_text().strip()
    ok = (current == expected)
    if not ok:
        raise AssertionError("test.txt hash mismatch! (Test set has changed.)")
    print("[OK] test.txt hash täsmää.")
    return True

def assert_no_overlap(train_list, val_list, test_list):
    a, b, c = set(train_list), set(val_list), set(test_list)
    if (not a.isdisjoint(b)) or (not a.isdisjoint(c)) or (not b.isdisjoint(c)):
        raise AssertionError("Split-overlap detected! (train/val/test päällekkäisyyksiä)")
    print("[OK] Ei päällekkäisyyksiä spliteissä.")