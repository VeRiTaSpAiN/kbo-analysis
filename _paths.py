"""
경로 부트스트랩 — 폴더를 나눈 뒤 import 가 계속 되게 합니다
============================================================
모듈이 `_1_수집/` · `_2_투구/` · `_3_타격/` · `_4_팀/` 으로 내려가면
파이썬이 `import _3_kbo_offense` 를 못 찾습니다. 모듈끼리도 평평하게
서로를 부르고 있어서(23곳) 그 안쪽 import 까지 전부 깨집니다.

**각 노트북 첫 코드 셀에서 이것만 먼저 부르면 됩니다.**

    import _paths                 # 이 줄이 sys.path 를 채웁니다
    import _3_kbo_offense as O    # 폴더가 나뉘어 있어도 이름만으로 import 됩니다

왜 이 파일은 최상위에 두나
--------------------------
노트북의 작업 폴더가 최상위라 `import _paths` 는 항상 됩니다. 여기서
나머지 폴더를 `sys.path` 에 얹어주면 그 뒤로는 파일이 어느 폴더에 있든
이름만으로 부를 수 있습니다.

아직 폴더를 안 나눴어도 그대로 동작합니다 — 없는 폴더는 건너뜁니다.
그래서 `_0_reorg.py` 를 돌리기 전에 노트북을 먼저 고쳐도 아무 문제 없습니다.
"""

import os
import sys

# .pyc 캐시(__pycache__)를 만들지 않습니다. 노트북은 첫 셀에서 이미 껐지만,
# 이 파일을 스크립트에서 바로 import 할 때도 남지 않게 여기서 한 번 더 끕니다.
# (_paths 자신의 .pyc 는 이 줄이 실행되기 전에 쓰이므로, 노트북 쪽 첫 셀이 본줄입니다.)
sys.dont_write_bytecode = True

ROOT = os.path.dirname(os.path.abspath(__file__))

# 단계별 모듈 폴더. 없으면 그냥 건너뜁니다(아직 안 나눈 상태).
STAGES = ["_1_수집", "_2_투구", "_3_타격", "_4_팀", "_5_수비"]

# 생성물이 모이는 곳. 노트북에서 base_dir=_paths.OUT 으로 넘기세요.
OUT = os.path.join(ROOT, "결과")

# 원본·중간 데이터 (여기는 안 옮깁니다)
RAW = os.path.join(ROOT, "raw")
RAW_BACKUP = os.path.join(ROOT, "raw_backup")
PITCHES = os.path.join(ROOT, "pitches")


def setup(verbose=False):
    """sys.path 에 최상위 + 단계 폴더를 얹습니다. 여러 번 불러도 안전합니다."""
    added = []
    for p in [ROOT] + [os.path.join(ROOT, d) for d in STAGES]:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
            added.append(os.path.basename(p) or p)
    os.makedirs(OUT, exist_ok=True)
    if verbose:
        print("sys.path 추가:", added or "(이미 되어 있음)")
        print("결과 폴더:", OUT)
    return added


def find(name):
    """생성물 경로. 폴더를 나누기 전 파일이 최상위에 남아 있어도 찾아냅니다.

        pd.read_csv(_paths.find("타격_선수.csv"))
    """
    for base in (OUT, ROOT):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    return os.path.join(OUT, name)      # 아직 없는 파일이면 만들 자리를 냅니다


# import 만 해도 적용되게 합니다 — 노트북에서 한 줄로 끝나도록.
setup()
