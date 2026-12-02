import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

# ==========================================
# --- НАСТРОЙКИ ВИЗУАЛИЗАЦИИ ---
# ==========================================
VIDEO_SOURCE = "./data/input_video.mp4"
MODEL_NAME = "yolov8s-seg.pt"

# УПРАВЛЕНИЕ РЕЖИМОМ ОТРИСОВКИ:
# "box"  - только прицельные рамки (уголки)
# "seg"  - только неоновые силуэты (сегментация)
# "both" - и рамки, и силуэты вместе
VIS_MODE = "seg"
VIDEO_OUTPUT = f"./data/output_video_{VIS_MODE}.mp4"

# Настройки сглаживания трекинга (Анти-мигание)
EMA_ALPHA = 0.35  # Плавность рамок (0.1 - очень плавно, 1.0 - без сглаживания)
MAX_MISSED_FRAMES = 12  # Сколько кадров держать объект по инерции при потере
MIN_HITS_TO_SHOW = 3  # Защита от ложных вспышек (минимум кадров для появления)
TRAIL_LENGTH = 35  # Длина хвоста трекинга на полу

# Цветовая палитра (BGR)
COLOR_CYAN = (255, 255, 0)
COLOR_MAGENTA = (255, 0, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_DARK = (20, 20, 20)
COLOR_GRAY = (80, 80, 80)


class TrackedObject:
    """Хранит состояние человека: сглаженные координаты, инерцию и буфер памяти."""

    def __init__(self, track_id, box, conf, mask):
        self.id = track_id
        self.box = np.array(box, dtype=np.float32)
        self.velocity = np.zeros(4, dtype=np.float32)
        self.conf = conf
        self.mask = mask
        self.missed_frames = 0
        self.hits = 1
        self.trail = [self._get_feet_pos()]

    def _get_feet_pos(self):
        x1, y1, x2, y2 = self.box
        return (int((x1 + x2) / 2), int(y2))

    def update(self, new_box, new_conf, new_mask):
        new_box = np.array(new_box, dtype=np.float32)

        # Вычисляем и сглаживаем скорость движения для инерции
        instant_vel = new_box - self.box
        self.velocity = 0.3 * instant_vel + 0.7 * self.velocity

        # EMA-сглаживание координат рамки и уверенности
        self.box = EMA_ALPHA * new_box + (1.0 - EMA_ALPHA) * self.box
        self.conf = 0.2 * new_conf + 0.8 * self.conf

        if new_mask is not None and len(new_mask) > 0:
            self.mask = np.array(new_mask, dtype=np.float32)

        self.missed_frames = 0
        self.hits += 1
        self._update_trail()

    def predict(self):
        """Двигает объект по инерции, если YOLO потеряла его в текущем кадре."""
        self.missed_frames += 1
        self.velocity *= 0.85
        self.box += self.velocity

        if self.mask is not None:
            dx = (self.velocity[0] + self.velocity[2]) / 2
            dy = (self.velocity[1] + self.velocity[3]) / 2
            self.mask += np.array([dx, dy], dtype=np.float32)

        self._update_trail()

    def _update_trail(self):
        self.trail.append(self._get_feet_pos())
        if len(self.trail) > TRAIL_LENGTH:
            self.trail.pop(0)


class SmoothTrackerManager:
    """Управляет всеми объектами в кадре и фильтрует мигания."""

    def __init__(self):
        self.tracks = {}

    def update(self, ids, boxes, confs, masks):
        updated_ids = set()

        for i, track_id in enumerate(ids):
            mask = masks[i] if (masks is not None and len(masks) > i) else None
            if track_id in self.tracks:
                self.tracks[track_id].update(boxes[i], confs[i], mask)
            else:
                self.tracks[track_id] = TrackedObject(
                    track_id, boxes[i], confs[i], mask
                )
            updated_ids.add(track_id)

        for track_id in list(self.tracks.keys()):
            if track_id not in updated_ids:
                self.tracks[track_id].predict()
                if self.tracks[track_id].missed_frames > MAX_MISSED_FRAMES:
                    del self.tracks[track_id]

        return [t for t in self.tracks.values() if t.hits >= MIN_HITS_TO_SHOW]


def draw_corner_box(img, bbox, color, thickness=2, corner_length=15):
    x1, y1, x2, y2 = map(int, bbox)
    cl = max(5, min(corner_length, (x2 - x1) // 4, (y2 - y1) // 4))

    cv2.line(img, (x1, y1), (x1 + cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + cl), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + cl), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - cl), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - cl), color, thickness, cv2.LINE_AA)


def draw_label(img, box, track_id, conf, vis_mode):
    """Рисует плашку с ID. В режиме 'seg' центрирует её над головой с выноской."""
    x1, y1, x2, y2 = map(int, box)
    label = f"ID:{track_id} | {int(conf*100)}%"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

    if vis_mode == "seg":
        # Центрируем плашку над головой человека
        center_x = int((x1 + x2) / 2)
        bx1 = center_x - (tw + 10) // 2
        by1 = y1 - 30
        by2 = y1 - 10
        # Линия-выноска к голове
        cv2.line(img, (center_x, y1), (center_x, by2), COLOR_CYAN, 1, cv2.LINE_AA)
        cv2.circle(img, (center_x, y1), 2, COLOR_CYAN, -1)
    else:
        # Выравниваем по левому верхнему углу рамки
        bx1 = x1
        by1 = y1 - 25
        by2 = y1 - 5

    bx2 = bx1 + tw + 10

    cv2.rectangle(img, (bx1, by1), (bx2, by2), COLOR_DARK, -1)
    cv2.rectangle(img, (bx1, by1), (bx2, by2), COLOR_CYAN, 1)
    cv2.putText(
        img,
        label,
        (bx1 + 5, by2 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )


def draw_hud(img, people_count, fps, current_frame, total_frames, vis_mode):
    h, w, _ = img.shape
    overlay = img.copy()

    cv2.rectangle(overlay, (0, 0), (w, 60), COLOR_DARK, -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

    cv2.line(img, (0, 60), (w, 60), COLOR_GRAY, 2)
    if total_frames > 0:
        progress_width = int((current_frame / total_frames) * w)
        cv2.line(img, (0, 60), (progress_width, 60), COLOR_CYAN, 3)
        cv2.circle(img, (progress_width, 60), 4, COLOR_WHITE, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    mode_names = {"box": "BBOX", "seg": "SEGMENTATION", "both": "HYBRID"}
    title = f"AI VISION ENGINE // MODE: {mode_names.get(vis_mode, 'HYBRID')}"
    cv2.putText(img, title, (20, 38), font, 0.65, COLOR_CYAN, 2, cv2.LINE_AA)

    progress_pct = int((current_frame / total_frames) * 100) if total_frames > 0 else 0
    stats_text = (
        f"PEOPLE: {people_count:02d} | FPS: {int(fps)} | REC: {progress_pct:02d}%"
    )
    text_size = cv2.getTextSize(stats_text, font, 0.6, 1)[0]
    cv2.putText(
        img,
        stats_text,
        (w - text_size[0] - 20, 38),
        font,
        0.6,
        COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )


def main():
    if VIS_MODE not in ["box", "seg", "both"]:
        raise ValueError("Ошибка: VIS_MODE должен быть 'box', 'seg' или 'both'!")

    use_segmentation = VIS_MODE in ["seg", "both"]
    use_boxes = VIS_MODE in ["box", "both"]

    model = YOLO(MODEL_NAME)
    tracker_manager = SmoothTrackerManager()

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = cv2.VideoWriter(VIDEO_OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    current_frame = 0
    pbar = tqdm(
        total=total_frames,
        desc=f"Рендеринг (режим '{VIS_MODE}')",
        unit="кадр",
        ncols=100,
        colour="cyan",
    )

    while cap.isOpened():
        success, raw_frame = cap.read()
        if not success:
            break

        current_frame += 1

        # 1. Запускаем трекинг (отключаем тяжелые retina_masks, если нужен только бокс)
        results = model.track(
            raw_frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=0.25,
            iou=0.5,
            verbose=False,
            retina_masks=use_segmentation,
        )

        # 2. Затемняем кадр для контраста аналитики
        frame = cv2.convertScaleAbs(raw_frame, alpha=0.80, beta=0)
        if use_segmentation:
            overlay = frame.copy()

        # Извлекаем данные из YOLO
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().numpy()
            masks = (
                results[0].masks.xy
                if (use_segmentation and results[0].masks is not None)
                else None
            )
        else:
            boxes, track_ids, confs, masks = [], [], [], None

        # 3. Обновляем сглаженный трекер
        active_tracks = tracker_manager.update(track_ids, boxes, confs, masks)
        people_count = len(active_tracks)

        # 4. Отрисовка объектов в зависимости от VIS_MODE
        for track in active_tracks:
            is_coasting = track.missed_frames > 0

            # --- СЕГМЕНТАЦИЯ (если 'seg' или 'both') ---
            if use_segmentation and track.mask is not None and len(track.mask) > 0:
                polygon = track.mask.astype(np.int32)
                cv2.fillPoly(overlay, [polygon], COLOR_CYAN)
                cv2.polylines(
                    frame,
                    [polygon],
                    isClosed=True,
                    color=COLOR_CYAN,
                    thickness=1 if is_coasting else 2,
                    lineType=cv2.LINE_AA,
                )

            # --- РАМКА (если 'box' или 'both') ---
            if use_boxes:
                draw_corner_box(
                    frame, track.box, COLOR_WHITE, thickness=2, corner_length=20
                )

            # --- ТРЕКИ ДВИЖЕНИЯ НА ПОЛУ ---
            if len(track.trail) > 1:
                points = np.hstack(track.trail).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(
                    frame,
                    [points],
                    isClosed=False,
                    color=COLOR_MAGENTA,
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )
            feet_x, feet_y = track.trail[-1]
            cv2.circle(frame, (feet_x, feet_y), 4, COLOR_MAGENTA, -1)

            # --- ТЕКСТОВАЯ ПЛАШКА (ID и Confidence) ---
            draw_label(frame, track.box, track.id, track.conf, VIS_MODE)

        # Смешиваем слой с масками только если включена сегментация
        if use_segmentation:
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

        # 5. Отрисовка верхнего дашборда
        draw_hud(frame, people_count, fps, current_frame, total_frames, VIS_MODE)

        out.write(frame)
        pbar.update(1)
        pbar.set_postfix({"Треков": people_count})

    pbar.close()
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\nГотово! Видео в режиме '{VIS_MODE}' сохранено: {VIDEO_OUTPUT}")


if __name__ == "__main__":
    main()
