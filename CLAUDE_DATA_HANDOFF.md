# Claude에서 공개 댓글 수집하기

이 프로젝트의 공개 페이지 수집기는 `src/collect_comments.py`입니다. Claude에게 프로젝트 폴더에서 명령을 실행하도록 요청하면 됩니다. 로그인, CAPTCHA, 차단, 속도 제한을 우회하지 않습니다. 페이지가 공개로 읽히지 않으면 수집을 중단합니다.

## 실행

```powershell
python -m pip install -r requirements.txt
python src/collect_comments.py --youtube "https://www.youtube.com/watch?v=영상ID" --dcinside "https://gall.dcinside.com/board/view/?id=갤러리ID&no=게시글번호"
```

YouTube 영상 여러 개 또는 DCInside 게시글 여러 개는 해당 옵션을 반복합니다. 기본 제한은 대상 URL당 최대 200개이며 대상 간/페이지 요청 간 2초 쉽니다. `--limit-per-target 500 --delay 3`으로 조절할 수 있습니다. CSV는 기본 `data/raw/claude_exports/comments_unlabeled.csv`에 추가 저장됩니다.

## 중요한 점

- 수집기는 공개 페이지에 보이는 댓글을 읽습니다. YouTube의 댓글 로딩과 DCInside의 페이지 구조가 바뀌면 일부/전체 댓글을 못 가져올 수 있습니다.
- 댓글이 꺼져 있거나, 로그인/연령/지역 제한, CAPTCHA, 403/429 등 차단 응답이면 우회하지 말고 멈춥니다.
- 대상 사이트 이용약관·정책, 데이터 이용 권리와 개인정보 처리 요건을 먼저 확인하세요. 사용자명, 프로필, IP 등은 저장하지 않습니다.
- `label`은 빈 값입니다. 수집만으로 비속어 여부를 판단하지 않으므로 사람이 확인한 라벨을 별도 파일에 붙인 다음 학습합니다.

## 학습 데이터 만들기

검토한 CSV를 `data/raw/annotated/`에 두고 `text,label,source` 열을 갖추세요. 라벨 값은 `clean` 또는 `offensive`입니다.

```powershell
python src/train.py --input data/raw/annotated
```
