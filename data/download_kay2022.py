"""
Download the participant-level source data from:

  Kay, L., Keogh, R., Andrillon, T., & Pearson, J. (2022). The pupillary light response
  as a physiological index of aphantasia, sensory and phenomenological imagery strength.
  eLife, 11, e72484. https://doi.org/10.7554/eLife.72484

The files are published by eLife under CC-BY 4.0 and are not redistributed here.
They are saved to data/kay2022/ and checked against the SHA-256 hashes of the copies
used for the results in this repository.

If the download is blocked (eLife's site sometimes rejects scripted requests), download
the four files by hand from https://elifesciences.org/articles/72484/figures
(Figure 1 source data 1 and 2, Figure 2 source data 1, Figure 3 source data 1),
put them in data/kay2022/, and run this script again to verify them.
"""
import hashlib, os, sys, urllib.request

BASE = "https://cdn.elifesciences.org/articles/72484/"
FILES = {
    "elife-72484-fig1-data1-v2.csv": "932c9c798afd1f85ab4586d4e0108b03cb72582d365a487ae304ba5fa7e435f3",
    "elife-72484-fig1-data2-v2.csv": "79b78aff41bc175f4d04a96a17352d10fab4e202ceec8ffd2d1dc602332e45c3",
    "elife-72484-fig2-data1-v2.csv": "3364bbd23a52f5ffa6c6af9cd88313c206b3bfe95fe03931215601789b4f7561",
    "elife-72484-fig3-data1-v2.csv": "bb994be4e1f47141e411a1952f49a415e14008db89bf34ba9cb9293d6d03fea1",
}
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kay2022")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    os.makedirs(DEST, exist_ok=True)
    ok = True
    for name, expected in FILES.items():
        path = os.path.join(DEST, name)
        if not os.path.exists(path):
            try:
                req = urllib.request.Request(BASE + name, headers={"User-Agent": "aphantasia-model/1.0"})
                with urllib.request.urlopen(req, timeout=30) as r, open(path, "wb") as f:
                    f.write(r.read())
                print(f"downloaded  {name}")
            except Exception as e:
                print(f"FAILED      {name}: {e}")
                ok = False
                continue
        got = sha256(path)
        if got == expected:
            print(f"verified    {name}")
        else:
            print(f"HASH DIFFERS {name} (file may be a newer version or an error page)")
            ok = False
    if not ok:
        print("\nSome files are missing or unverified. See the docstring at the top of this "
              "script for manual download instructions.")
        sys.exit(1)


if __name__ == "__main__":
    main()
