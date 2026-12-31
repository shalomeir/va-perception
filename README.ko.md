# va-perception

[English](README.md)

Claude Code와 Codex가 영상과 오디오를 보고 들을 수 있게 해 주는 에이전트 스킬입니다. 로컬 파일도 되고 YouTube, TikTok, Instagram, X 주소도 됩니다.

주된 역할은 **소리**입니다. 코딩 에이전트는 이미지를 잘 읽으므로 화면은 뽑아 낸 프레임을 보고 직접 판단합니다. 스킬은 에이전트가 듣지 못하는 대사, 목소리 톤, 음악, 효과음을 채워 줍니다. 다섯 가지 분석을 돌려 `report.md` 하나와 타임스탬프가 찍힌 컨택트 시트를 남기고, 에이전트는 그 이미지를 열어 봅니다.

| 분석 | 도구 | 결과 |
|---|---|---|
| 구조 | ffmpeg | 컷 위치, 샷 수, 평균 샷 길이, 검은 화면, 무음 구간, LUFS |
| 화면 | ffmpeg, Pillow | 컷 직후 프레임과 고르게 뽑은 프레임을 4×3 시트로 묶고 시각을 찍어 둠 |
| 음성 | ElevenLabs Scribe v2(직접 또는 Vercel AI Gateway), whisper.cpp(오프라인) | 시각, 화자, 웃음 같은 소리 이벤트가 붙은 전사 |
| 영상 이해 | Gemini 3.8 Flash(직접 또는 AI Gateway). 응답이 없으면 3.6 Flash로 넘어감 | 목소리 톤, 음악, 효과음, 프레임과 견줘 볼 장면별 타임라인, 질문에 대한 답과 근거 시각 |
| 음악 | librosa, 필요하면 demucs | BPM, 박자, 키와 Camelot 표기, 구간, 에너지 피크, 보컬 구간 |

[claude-video-vision](https://github.com/jordanrendric/claude-video-vision)을 참고해서 새로 만들었습니다. MCP 서버 대신 `uv` 스크립트 두 개짜리 스킬이라, 같은 폴더를 Claude Code, Codex CLI, 그리고 그 스킬 폴더를 읽는 데스크톱 앱에서 그대로 씁니다.

## 아직 필요한가요?

모델이 영상과 소리를 직접 다루게 되면서 점점 덜 필요해지고 있습니다. 2026년 12월에 간단히 비교해 보니 Codex 0.180.0과 GPT-6.3 Astra는 영상을 직접 보고 들었고, Claude Code는 프레임은 봤지만 소리는 듣지 못했습니다. 쓰는 에이전트가 이미 소리를 듣는다면 컷 시각, 음량, BPM, 키처럼 측정이 필요할 때만 쓰면 됩니다.

## 설치

uv와 ffmpeg가 필요합니다. 주소로 받으려면 yt-dlp를, 오프라인 전사를 쓰려면 whisper.cpp를 같이 설치합니다.

```bash
brew install uv ffmpeg yt-dlp whisper-cpp   # macOS
git clone https://github.com/shalomeir/va-perception.git
cd va-perception && ./install.sh
```

`install.sh`는 `skills/va-perception`을 `~/.claude/skills/`와 `~/.codex/skills/`에 링크하고 `setup`을 실행합니다. `setup`은 `~/.config/va-perception/.env`(권한 600)를 만들고, 설치된 도구와 등록된 키를 보여 줍니다.

## 키 설정

키가 하나도 없어도 돌아갑니다. ffmpeg 구조 분석, 프레임, whisper.cpp 전사, 음악 분석은 모두 내 컴퓨터 안에서 끝납니다. 키를 넣으면 Gemini 영상 이해와 ElevenLabs 전사가 더해집니다.

### 키를 두는 곳

```
~/.config/va-perception/.env
```

다른 곳에는 두지 않습니다.

- 스킬 폴더나 이 저장소 안에 두지 않습니다. `.gitignore`가 `.env`와 인증 파일을 막아 주긴 하지만, 저장소 밖에 두면 `git pull`이나 재설치, 포크를 해도 키가 그대로 남습니다.
- 셸 프로필(`~/.zshrc`)에만 넣어 두지 않습니다. Claude나 Codex 데스크톱 앱은 셸 프로필을 읽지 않고 뜨는 경우가 많아서, 환경변수가 안 보일 수 있습니다. 이 파일은 어디서 실행하든 읽힙니다.
- 프로세스 환경변수가 이 파일보다 우선합니다. CI나 한 번만 다른 키로 돌릴 때 쓰면 됩니다.
- 다른 파일을 쓰려면 `VAP_ENV_FILE=/경로/파일`을 지정합니다.

### 둘 중 하나를 고릅니다

| | 변수 | 발급처 | 쓰이는 곳 |
|---|---|---|---|
| A. 제공사 키 | `GEMINI_API_KEY`(`GOOGLE_API_KEY`도 인식) | [Google AI Studio](https://aistudio.google.com/apikey) | Gemini 3.8 Flash 영상 이해 |
| | `ELEVENLABS_API_KEY` | [ElevenLabs API 키 화면](https://elevenlabs.io/app/settings/api-keys). 권한을 제한한 키라면 *Speech to Text*만 있으면 됩니다 | Scribe v2 전사(화자, 소리 이벤트 포함) |
| B. 게이트웨이 키 하나 | `AI_GATEWAY_API_KEY` | Vercel 대시보드의 AI Gateway, API Keys | `google/gemini-3.8-flash`, `elevenlabs/scribe-v2` |

섞어 써도 됩니다. 예를 들어 Gemini는 직접 부르고 전사만 게이트웨이로 보낼 수 있습니다. 둘 다 있으면 직접 키를 먼저 쓰고, `VAP_PROVIDER=gateway`를 주면 게이트웨이만 씁니다.

### 넣고 확인하기

```bash
$EDITOR ~/.config/va-perception/.env
uv run --script skills/va-perception/scripts/vap.py setup
# key  GEMINI_API_KEY      set
# route vision → direct · stt → elevenlabs
```

`setup`은 키가 들어 있는지만 알려 주고 값은 출력하지 않습니다. 파일을 다른 사용자도 읽을 수 있으면 경고를 띄웁니다. 주석이 달린 전체 템플릿은 [`.env.example`](.env.example)에 있습니다.

### 오프라인 전사

```bash
brew install whisper-cpp
uv run --script skills/va-perception/scripts/vap.py setup --whisper-model large-v3-turbo-q5_0   # 약 550MB, 처음 한 번
```

음성용 키가 없으면 자동으로 이 모델을 씁니다. `VAP_STT_BACKEND=whisper`를 주면 키가 있어도 오디오를 밖으로 보내지 않습니다.

## 사용

에이전트에게 파일이나 주소를 주고 물어보면 스킬이 알아서 붙습니다. 예: "이 광고에서 뭘 주장해? ~/Downloads/ad.mp4". 직접 실행할 수도 있습니다.

```bash
S=skills/va-perception/scripts
uv run --script $S/vap.py watch ad.mp4 -q "어떤 제품이 나오고 무슨 효과를 주장해?"
uv run --script $S/vap.py watch https://youtube.com/shorts/... --music --stems
uv run --script $S/vap.py frames ad.mp4 --at 12.4,13.0 --width 1280
uv run --script $S/vap.py transcribe ad.mp4 --keyterm "일리윤" --language ko
uv run --script $S/vap.py gemini ad.mp4 --start 0:20 --end 0:40 -q "자막을 전부 읽어 줘"
uv run --script $S/music.py track.mp3 --stems
```

결과는 `~/.cache/va-perception/<이름>-<해시>/`에 쌓입니다. `report.md`, `analysis.json`, `transcript.{json,md}`, `gemini.{json,md}`, `music.json`, `frames/`, `frames/sheets/`가 생깁니다.

## 비용과 한계

- Gemini는 1분짜리 영상에 입력 토큰 1만 5천~2만 개 정도가 들고, 3.8 Flash 기준 1~2센트입니다. 리포트마다 예상 비용이 찍힙니다.
- ElevenLabs Scribe는 오디오 길이(분)만큼 과금됩니다. whisper.cpp는 무료입니다.
- whisper.cpp는 음악만 나오거나 조용한 구간에서 없는 말을 지어낼 때가 있고(`*Piano music*`, 같은 구절 반복), 화자를 나누지 못합니다.
- Gemini가 작은 자막을 잘못 읽을 수 있습니다. `--width 1280` 프레임으로 직접 확인합니다.
- `--stems`를 처음 쓰면 일회용 uv 환경에 torch(약 1GB)를 설치합니다. 그다음부터 Apple Silicon에서는 1분짜리 영상을 1분도 안 걸려 분리합니다.

## 라이선스

MIT
