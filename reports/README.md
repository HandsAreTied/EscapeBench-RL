# The Great Escape 보고서

- [PowerPoint 보고서](The_Great_Escape.pptx)
- [PDF 보기](The_Great_Escape.pdf)
- [전체 슬라이드 미리보기](previews/contact_sheet.png)

작성자: **20210024 김재현**. 표지를 포함한 본문 15장과 부록 2장으로 구성했다. Expert 기반 SFT의 부분적 효과, RL 추가 학습의 한계, 행동 기록에 근거한 해석과 후속 실험 방향을 다룬다.

본문, 도식과 표는 PowerPoint에서 편집할 수 있다. 7개 그래프에는 편집용 데이터가 포함되어 있다. 강의 수식은 원본 PDF 캡처, 프로젝트 고유 수식은 SVG 이미지다. PDF와 미리보기는 Microsoft PowerPoint에서 출력했다.

본문은 Noto Sans KR, 표의 영문과 숫자는 Times New Roman, 표의 한글은 Noto Sans KR를 사용했다. 표는 색상 배경과 세로선을 제거한 논문 스타일이다. Behavior Cloning, PPO, GAIL과 GAE의 강의 수식은 원본 PDF에서 직접 캡처했다. 프로젝트 고유 수식은 Computer Modern 계열의 SVG 이미지로 넣었다. 같은 모양으로 편집하려면 본문과 표에 사용한 글꼴이 필요하다. 글꼴 설치 여부와 관계없이 확인하려면 PDF를 사용한다.

EscapeBench 논문의 환경과 Agent 사례, 강의자료의 학습 개념 그림을 원문에서 캡처해 넣었다. 슬라이드별 출처와 계산 범위는 발표자 주석에 기록했다. `slide_content.json`은 슬라이드 문안과 주석, `build_manifest.json`은 검증 결과와 원본 자료 해시를 담고 있다.

`data/paired_progress_ci.json`은 같은 평가 Seed에서 SFT+GAIL-PPO와 SFT의 최종 Progress 차이에 대한 95% paired t 근사구간이다. 네 평가 Seed의 변동을 나타내며, 독립적인 반복 학습의 불확실성을 뜻하지 않는다.
