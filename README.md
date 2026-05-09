# chemical-structure-figures

Chemical structure figure skill for Codex and other agents that support `SKILL.md`.

이 저장소는 화학식·분자구조 그림을 제안서, 슬라이드, SVG, PNG, PPTX에 넣을 때 다음 절차를 강제하는 에이전트 스킬입니다.

- 대상 물질의 enantiomeric SMILES를 먼저 확인한다.
- 확인한 SMILES를 RDKit으로 투명 배경 렌더링한다.
- RDKit 렌더링 결과를 기준으로 입체화학, 원자 배치, 결합 방향, 스케일을 유지한다.
- 필요 시 동봉된 `render_structure.py`로 라벨 크기, 결합선 굵기, 구조 스케일, 다중결합 간격을 조정한다.

## Install

GitHub 저장소로 공개한 뒤 아래처럼 설치합니다.

```bash
npx skills add <owner>/<repo> --skill chemical-structure-figures -g
```

또는 스킬 경로를 직접 지정할 수 있습니다.

```bash
npx skills add https://github.com/<owner>/<repo>/tree/main/skills/chemical-structure-figures -g
```

저장소에 이 스킬 하나만 둘 경우에는 전체 저장소 설치도 가능합니다.

```bash
npx skills add <owner>/<repo> -g
```

## Repository Layout

```text
skills/
  chemical-structure-figures/
    SKILL.md
    scripts/
      render_structure.py
```

## Runtime Dependencies

`render_structure.py`를 실행하려면 Python 환경에 아래 패키지가 필요합니다.

```bash
python -m pip install rdkit numpy pillow
```

환경에 따라 RDKit 설치 방식은 다를 수 있습니다. 기존 연구용 conda 환경에 RDKit이 있다면 그 환경에서 실행하면 됩니다.

## Smoke Test

```bash
python skills/chemical-structure-figures/scripts/render_structure.py \
  --smiles 'CC(=O)C' \
  --out /tmp/acetone.svg \
  --size 560x360 \
  --allow-undefined-stereo \
  --fallback only
```
