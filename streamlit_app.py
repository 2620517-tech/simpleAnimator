"""Sketch Animator — 키프레임 애니메이션 + Stability AI sketch control"""

import io
import os

import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

try:
    from streamlit_drawable_canvas import st_canvas
    HAS_CANVAS = True
except Exception:
    HAS_CANVAS = False

FIELDS = ("x", "y", "w", "h", "rot")
PREVIEW_MAX = 384
STABILITY_SKETCH_URL = "https://api.stability.ai/v2beta/stable-image/control/sketch"


def get_api_key():
    ss = st.session_state
    if ss.get("stability_key"):
        return ss["stability_key"].strip()
    try:
        if "STABILITY_API_KEY" in st.secrets:
            return str(st.secrets["STABILITY_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("STABILITY_API_KEY", "").strip()


def generate_with_stability(sketch_png, prompt, api_key, control_strength=0.7, seed=0, negative=""):
    src = Image.open(io.BytesIO(sketch_png)).convert("RGBA")
    bg = Image.new("RGBA", src.size, (255, 255, 255, 255))
    bg.alpha_composite(src)
    img = bg.convert("RGB").resize((1024, 1024))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    data = {"prompt": prompt, "control_strength": str(control_strength),
            "output_format": "png", "seed": str(int(seed))}
    if negative:
        data["negative_prompt"] = negative
    resp = requests.post(
        STABILITY_SKETCH_URL,
        headers={"Authorization": f"Bearer {api_key}", "Accept": "image/*"},
        files={"image": ("sketch.png", buf, "image/png")},
        data=data, timeout=120)
    if resp.status_code == 200:
        return Image.open(io.BytesIO(resp.content)).convert("RGBA")
    raise RuntimeError(f"{resp.status_code}: {resp.text[:300]}")


def init_state():
    ss = st.session_state
    ss.setdefault("canvas_w", 512)
    ss.setdefault("canvas_h", 512)
    ss.setdefault("total_frames", 24)
    ss.setdefault("fps", 12)
    ss.setdefault("current_frame", 0)
    ss.setdefault("boxes", [])
    ss.setdefault("selected_box_id", None)
    ss.setdefault("next_box_id", 1)
    ss.setdefault("s_tx", 256)
    ss.setdefault("s_ty", 256)
    ss.setdefault("s_tw", 120)
    ss.setdefault("s_th", 120)
    ss.setdefault("s_trot", 0)


def get_selected_box():
    for b in st.session_state.boxes:
        if b["id"] == st.session_state.selected_box_id:
            return b
    return None


def add_box():
    ss = st.session_state
    bid = ss.next_box_id
    ss.next_box_id += 1
    palette = ["#4C9AFF", "#FF6B6B", "#51CF66", "#FFD43B", "#CC5DE8", "#FF922B"]
    ss.boxes.append({
        "id": bid, "name": f"Box {bid}", "prompt": "",
        "color": palette[(bid - 1) % len(palette)],
        "sketch_png": None, "ai_image": None, "keyframes": [],
        "work": {"x": 256, "y": 256, "w": 120, "h": 120, "rot": 0},
        "seed": 0,
    })
    ss.selected_box_id = bid


def delete_box(box_id):
    ss = st.session_state
    ss.boxes = [b for b in ss.boxes if b["id"] != box_id]
    if ss.selected_box_id == box_id:
        ss.selected_box_id = ss.boxes[0]["id"] if ss.boxes else None


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def transform_at(box, frame):
    kfs = sorted(box["keyframes"], key=lambda k: k["frame"])
    if not kfs:
        return None
    if frame <= kfs[0]["frame"]:
        return {f: kfs[0][f] for f in FIELDS}
    if frame >= kfs[-1]["frame"]:
        return {f: kfs[-1][f] for f in FIELDS}
    for a, b in zip(kfs, kfs[1:]):
        if a["frame"] <= frame <= b["frame"]:
            span = b["frame"] - a["frame"]
            t = 0.0 if span == 0 else (frame - a["frame"]) / span
            return {f: a[f] + (b[f] - a[f]) * t for f in FIELDS}
    return {f: kfs[-1][f] for f in FIELDS}


def set_keyframe(box, frame, transform):
    for kf in box["keyframes"]:
        if kf["frame"] == frame:
            kf.update(transform)
            return
    box["keyframes"].append({"frame": frame, **transform})


def delete_keyframe(box, frame):
    box["keyframes"] = [k for k in box["keyframes"] if k["frame"] != frame]


def _hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def render_frame(boxes, frame, size, scale=1.0, show_labels=True):
    W, H = max(1, int(size[0] * scale)), max(1, int(size[1] * scale))
    img = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    for box in boxes:
        t = transform_at(box, frame)
        if t is None:
            continue
        w = max(1, int(round(t["w"] * scale)))
        h = max(1, int(round(t["h"] * scale)))
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        r, g, b = _hex_to_rgb(box["color"])
        if box.get("ai_image") is not None:
            layer.alpha_composite(box["ai_image"].convert("RGBA").resize((w, h)))
        else:
            d.rectangle([0, 0, w - 1, h - 1], fill=(r, g, b, 200),
                        outline=(30, 30, 30, 255), width=2)
        if show_labels and font is not None:
            d.text((4, 4), box.get("name", ""), fill=(20, 20, 20, 255), font=font)
        rotated = layer.rotate(t["rot"], expand=True, resample=Image.BICUBIC)
        cx, cy = int(round(t["x"] * scale)), int(round(t["y"] * scale))
        img.alpha_composite(rotated, (cx - rotated.width // 2, cy - rotated.height // 2))
    return img.convert("RGB")


def _signature(boxes):
    sig = []
    for box in boxes:
        kfs = tuple((kf["frame"], kf["x"], kf["y"], kf["w"], kf["h"], kf["rot"])
                    for kf in sorted(box["keyframes"], key=lambda k: k["frame"]))
        ai_bytes = None
        ai = box.get("ai_image")
        if ai is not None:
            b = io.BytesIO()
            ai.convert("RGBA").save(b, format="PNG")
            ai_bytes = b.getvalue()
        sig.append((box["color"], kfs, ai_bytes))
    return tuple(sig)


@st.cache_data(show_spinner=False)
def export_gif_cached(signature, total, w, h, fps, interp):
    boxes = []
    for (color, kfs, ai_bytes) in signature:
        ai_img = Image.open(io.BytesIO(ai_bytes)).convert("RGBA") if ai_bytes else None
        boxes.append({"name": "", "color": color, "ai_image": ai_img,
                      "keyframes": [dict(zip(("frame",) + FIELDS, kf)) for kf in kfs]})
    interp = max(1, int(interp))
    total = max(1, total)
    steps = (total - 1) * interp + 1
    frames = [render_frame(boxes, i / interp, (w, h), scale=1.0, show_labels=False)
              for i in range(steps)]
    buf = io.BytesIO()
    duration = max(1, int(round(1000 / (max(1, fps) * interp))))
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:],
                   duration=duration, loop=0, disposal=2)
    return buf.getvalue()


def sidebar():
    ss = st.session_state
    with st.sidebar:
        st.header("🔑 AI 설정")
        ss.stability_key = st.text_input(
            "Stability API Key", value=ss.get("stability_key", ""), type="password",
            help="발급: https://platform.stability.ai/account/keys")
        st.caption("🟢 키 인식됨" if get_api_key() else "⚪ 키 없음 — 사각형으로만 동작")
        st.divider()
        st.header("🎬 프로젝트 설정")
        ss.canvas_w = st.number_input("캔버스 너비", 64, 2048, ss.canvas_w, step=32)
        ss.canvas_h = st.number_input("캔버스 높이", 64, 2048, ss.canvas_h, step=32)
        ss.total_frames = st.number_input("총 프레임 수", 1, 600, ss.total_frames)
        ss.fps = st.number_input("FPS", 1, 60, ss.fps)
        st.divider()
        st.header("📦 상자 목록")
        if st.button("➕ 새 상자 추가", use_container_width=True):
            add_box()
        if not ss.boxes:
            st.caption("상자가 없습니다. 새 상자를 추가하세요.")
        for b in ss.boxes:
            cols = st.columns([5, 1])
            mark = "🔹" if b["id"] == ss.selected_box_id else "▫️"
            if cols[0].button(f"{mark} {b['name']} ({len(b['keyframes'])} kf)",
                              key=f"sel_{b['id']}", use_container_width=True):
                ss.selected_box_id = b["id"]
            if cols[1].button("🗑", key=f"del_{b['id']}"):
                delete_box(b["id"])
                st.rerun()


def box_settings(box):
    st.subheader("📝 상자 속성")
    c1, c2 = st.columns(2)
    box["name"] = c1.text_input("이름", box["name"], key=f"name_{box['id']}")
    box["color"] = c2.color_picker("색상 (placeholder)", box["color"], key=f"color_{box['id']}")
    box["prompt"] = st.text_area("프롬프트 / 코멘트 (그림 AI에게 줄 묘사)", box["prompt"],
                                 key=f"prompt_{box['id']}",
                                 placeholder="예) a small red robot, side view, flat cartoon style",
                                 height=80)

    with st.expander("✏️ 스케치 (선택 — 나중에 AI 입력으로 사용)"):
        if HAS_CANVAS:
            res = st_canvas(fill_color="rgba(0,0,0,0)", stroke_width=3, stroke_color="#000000",
                            background_color="#FFFFFF", height=200, width=200,
                            drawing_mode="freedraw", update_streamlit=True,
                            key=f"canvas_{box['id']}")
            st.caption("그린 뒤 아래 버튼을 눌러 저장하세요.")
            if st.button("💾 스케치 저장", key=f"savesketch_{box['id']}", use_container_width=True):
                if res is not None and res.image_data is not None:
                    im = Image.fromarray(res.image_data.astype("uint8"), "RGBA")
                    buf = io.BytesIO()
                    im.save(buf, format="PNG")
                    box["sketch_png"] = buf.getvalue()
                    st.toast("스케치 저장됨")
                else:
                    st.toast("그림이 비어 있습니다.")
            if box.get("sketch_png"):
                st.image(box["sketch_png"], width=120, caption="저장된 스케치")
        else:
            st.info("스케치 캔버스를 쓰려면 `pip install streamlit-drawable-canvas` 후 다시 실행하세요.")

    with st.expander("🎨 AI 그림 생성 (Stability sketch control)"):
        key = get_api_key()
        c1, c2 = st.columns(2)
        strength = c1.slider("스케치 반영 강도", 0.0, 1.0, 0.7, 0.05, key=f"cs_{box['id']}",
                             help="높을수록 스케치 형태를 충실히 따름")
        box["seed"] = int(c2.number_input("시드 (프레임 일관성)", 0, 2_000_000_000,
                                          int(box.get("seed", 0)), key=f"seed_{box['id']}"))
        neg = st.text_input("네거티브 프롬프트 (선택)", key=f"neg_{box['id']}")
        ready = bool(key and box.get("sketch_png") and box.get("prompt"))
        if st.button("✨ 이 상자 그림 생성", key=f"gen_{box['id']}",
                     use_container_width=True, disabled=not ready):
            try:
                with st.spinner("Stability AI 생성 중..."):
                    box["ai_image"] = generate_with_stability(
                        box["sketch_png"], box["prompt"], key, strength, box["seed"], neg)
                st.toast("AI 그림 생성 완료")
            except Exception as e:
                st.error(f"생성 실패: {e}")
        if not ready:
            missing = []
            if not key:
                missing.append("API 키")
            if not box.get("sketch_png"):
                missing.append("저장된 스케치")
            if not box.get("prompt"):
                missing.append("프롬프트")
            st.caption("필요: " + ", ".join(missing))
        if box.get("ai_image") is not None:
            st.image(box["ai_image"], width=160, caption="AI 결과 (미리보기·GIF에 반영됨)")
            if st.button("↩️ AI 결과 지우기(사각형으로)", key=f"clrai_{box['id']}"):
                box["ai_image"] = None
                st.rerun()


def keyframe_editor(box):
    ss = st.session_state
    st.subheader("🎞 키프레임 편집기")
    ss.current_frame = st.slider("현재 프레임", 0, max(0, ss.total_frames - 1),
                                 min(ss.current_frame, ss.total_frames - 1))
    nav = (box["id"], ss.current_frame)
    if ss.get("_nav") != nav:
        t = transform_at(box, ss.current_frame) or box.get("work")
        if t:
            ss.s_tx, ss.s_ty, ss.s_tw, ss.s_th, ss.s_trot = (
                int(t["x"]), int(t["y"]), int(t["w"]), int(t["h"]), int(t["rot"]))
        ss._nav = nav
    ss.s_tx = _clamp(int(ss.s_tx), 0, ss.canvas_w)
    ss.s_ty = _clamp(int(ss.s_ty), 0, ss.canvas_h)
    ss.s_tw = _clamp(int(ss.s_tw), 1, ss.canvas_w)
    ss.s_th = _clamp(int(ss.s_th), 1, ss.canvas_h)
    with st.form("transform_form"):
        st.markdown("**작업용 트랜스폼** — 조정 후 아래 버튼으로 저장 (조정 중엔 새로고침 안 함)")
        c1, c2 = st.columns(2)
        c1.slider("X 위치", 0, ss.canvas_w, key="s_tx")
        c2.slider("Y 위치", 0, ss.canvas_h, key="s_ty")
        c1.slider("너비", 1, ss.canvas_w, key="s_tw")
        c2.slider("높이", 1, ss.canvas_h, key="s_th")
        st.slider("회전(방향, °)", -180, 180, key="s_trot")
        saved = st.form_submit_button("💾 현재 프레임에 키프레임 저장", use_container_width=True)
    box["work"] = {"x": ss.s_tx, "y": ss.s_ty, "w": ss.s_tw, "h": ss.s_th, "rot": ss.s_trot}
    if saved:
        set_keyframe(box, ss.current_frame,
                     {"x": ss.s_tx, "y": ss.s_ty, "w": ss.s_tw, "h": ss.s_th, "rot": ss.s_trot})
        st.toast(f"프레임 {ss.current_frame}에 키프레임 저장")
    if st.button("🗑 현재 프레임 키프레임 삭제", use_container_width=True):
        delete_keyframe(box, ss.current_frame)
        st.toast(f"프레임 {ss.current_frame} 키프레임 삭제")
    if box["keyframes"]:
        st.caption("저장된 키프레임: " + ", ".join(
            str(k["frame"]) for k in sorted(box["keyframes"], key=lambda x: x["frame"])))
    else:
        st.caption("아직 키프레임이 없습니다. 최소 2개를 만들면 보간이 시작됩니다.")


def preview_and_export():
    ss = st.session_state
    size = (ss.canvas_w, ss.canvas_h)
    st.subheader("👁 미리보기 (축소 렌더)")
    scale = min(1.0, PREVIEW_MAX / max(size))
    prev = render_frame(ss.boxes, ss.current_frame, size, scale=scale, show_labels=True)
    st.image(prev, caption=f"프레임 {ss.current_frame} / {ss.total_frames - 1}  (×{scale:.2f})")
    st.divider()
    st.subheader("📤 내보내기")
    interp = st.slider("보간 세밀도 (서브프레임 배수) — 클수록 부드러움", 1, 8, 1)
    if st.button("🎞 GIF 생성", use_container_width=True):
        if not ss.boxes or all(len(b["keyframes"]) == 0 for b in ss.boxes):
            st.warning("키프레임이 있는 상자가 필요합니다.")
        else:
            with st.spinner("렌더링 중..."):
                gif_bytes = export_gif_cached(
                    _signature(ss.boxes), ss.total_frames, ss.canvas_w, ss.canvas_h, ss.fps, interp)
            st.image(gif_bytes, caption="결과 애니메이션 (원본 크기)")
            st.download_button("⬇️ GIF 다운로드", gif_bytes, file_name="animation.gif",
                               mime="image/gif", use_container_width=True)


def main():
    st.set_page_config(page_title="Sketch Animator", page_icon="🎬", layout="wide")
    init_state()
    st.title("🎬 Sketch Animator")
    st.caption("스케치+프롬프트로 상자를 묘사하고, 키프레임 애니메이션 후 Stability AI로 그림을 생성합니다.")
    sidebar()
    box = get_selected_box()
    if box is None:
        st.info("⬅️ 사이드바에서 **새 상자 추가**를 눌러 시작하세요.")
        return
    left, right = st.columns([1, 1])
    with left:
        box_settings(box)
        keyframe_editor(box)
    with right:
        preview_and_export()


if __name__ == "__main__":
    main()