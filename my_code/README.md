# my_code

수업 노트북 말고 직접 만든 파이썬 파일 모음.

| 파일 | 내용 |
|---|---|
| camera_test.py | 카메라 연결 확인 |
| camera_test_2.py | 수업 시간에 실습한 탁구공 검출 (원본 그대로) |
| camera_test_3.py | 탁구공 검출 정리 버전 |
| meow.py | MediaPipe 손 인식 |
| prac_day4.py | 손으로 공 만지면 색 바뀌기 (Day 4 프로젝트) |
| kamehameha.py | 에네르기파 |
| portal.py | 포탈 |

## 실행

저장소 폴더 어디서든, venv를 안 켜도 됩니다.

```bash
cd ~/Documents/git/Vision-LLM-20233656
python3 my_code/portal.py
```

- 모델(`src/models`)과 이미지(`src/images`) 경로는 파일 위치 기준으로 찾아서, 어느 폴더에서 실행해도 됩니다.
- MediaPipe를 쓰는 파일은 venv 밖에서 실행되면 `~/vision-llm/.venv` 파이썬으로 알아서 다시 실행됩니다.
- VS Code ▶ 버튼도 `.vscode/settings.json`에 venv 파이썬이 지정돼 있어서 그대로 됩니다. (File → Open Folder로 저장소 폴더를 열어야 적용)
