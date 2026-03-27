import cv2
import pandas as pd
import argparse
import numpy as np
from ultralytics import YOLO

# Глобальная переменная для точек стола
points = []


def select_points(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 4:
            points.append((x, y))
            print(f"Точка {len(points)} добавлена: ({x}, {y})")


def save_report(events, filename="stats.txt"):
    if not events: return "Событий не зафиксировано."

    df = pd.DataFrame(events)
    report_lines = ["--- ОТЧЕТ ПО ДЕТЕКЦИИ СТОЛА ---\n"]
    delays = []

    for i in range(1, len(df)):
        # Ищем пару: Стол стал пустым -> Новый подход
        if df.iloc[i]['event'] == 'Approach' and df.iloc[i - 1]['event'] == 'Empty':
            delay = df.iloc[i]['timestamp'] - df.iloc[i - 1]['timestamp']

            # ФИЛЬТРАЦИЯ: игнорируем интервалы менее 3 секунд
            if delay >= 3:
                delays.append(delay)
                report_lines.append(
                    f"Интервал ожидания: {delay:.2f} сек. (с {df.iloc[i - 1]['timestamp']:.1f}с по {df.iloc[i]['timestamp']:.1f}с)\n")
            else:
                report_lines.append(f"Игнорируем слишком короткий интервал: {delay:.2f} сек. (вероятно, шум)\n")

    if delays:
        avg_delay = sum(delays) / len(delays)
        report_lines.append(f"\nСРЕДНЕЕ ВРЕМЯ (с фильтрацией <{3}с): {avg_delay:.2f} сек.\n")

    with open(filename, "w", encoding="utf-8") as f:
        f.writelines(report_lines)
    return "".join(report_lines)


def main(video_path):
    global points
    model = YOLO('yolov8m.pt')
    cap = cv2.VideoCapture(video_path)

    ret, frame = cap.read()
    if not ret: return

    # --- ВЫБОР 4 ТОЧЕК ---
    cv2.namedWindow("Select 4 Points")
    cv2.setMouseCallback("Select 4 Points", select_points)

    print("Кликните 4 раза, чтобы задать углы столика. Затем нажмите любую клавишу.")
    while len(points) < 4:
        temp_frame = frame.copy()
        for p in points:
            cv2.circle(temp_frame, p, 5, (0, 0, 255), -1)
        if len(points) > 1:
            cv2.polylines(temp_frame, [np.array(points)], False, (0, 255, 255), 2)
        cv2.imshow("Select 4 Points", temp_frame)
        if cv2.waitKey(1) & 0xFF == 27: break  # ESC для выхода

    cv2.destroyWindow("Select 4 Points")
    polygon = np.array(points, np.int32)

    # Настройки
    events = []
    is_occupied = False
    COOLDOWN_TIME = 5.0  # Время в секундах, которое мы ждем, прежде чем объявить стол пустым
    last_seen_timestamp = 0  # Время последнего обнаружения человека в зоне

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output.mp4', fourcc, cap.get(cv2.CAP_PROP_FPS),
                          (int(cap.get(3)), int(cap.get(4))))

    print("\nУПРАВЛЕНИЕ:")
    print("D - Вперед +5с | A - Назад -5с | Q - Выход")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # 1. Детекция и трекинг (Medium модель лучше видит спины)
            results = model.track(frame, persist=True, classes=[0], conf=0.25, verbose=False)

            detected_now = False
            current_time_sec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            if results[0].boxes:
                for box in results[0].boxes.xyxy:
                    x1, y1, x2, y2 = map(int, box)
                    # Точка "в ногах" — самая стабильная для детекции у стола
                    feet_point = ((x1 + x2) // 2, y2)

                    if cv2.pointPolygonTest(polygon, feet_point, False) >= 0:
                        detected_now = True
                        last_seen_timestamp = current_time_sec  # Сбрасываем таймер при каждом обнаружении
                        break

            # 2. ЛОГИКА ГИСТЕРЕЗИСА (Сглаживание)
            # Стол считается занятым, если человек виден СЕЙЧАС
            # ИЛИ если с момента последнего обнаружения прошло меньше COOLDOWN_TIME
            time_since_last_seen = current_time_sec - last_seen_timestamp
            stable_occupied = time_since_last_seen < COOLDOWN_TIME

            # 3. ФИКСАЦИЯ СОБЫТИЙ ДЛЯ ОТЧЕТА
            if stable_occupied and not is_occupied:
                is_occupied = True
                events.append({'timestamp': current_time_sec, 'event': 'Approach'})
                print(f"[{current_time_sec:.1f}s] СТАТУС: Занято / Подход")

            elif not stable_occupied and is_occupied:
                is_occupied = False
                # Вычитаем COOLDOWN_TIME, чтобы в статистику попало реальное время ухода
                actual_empty_time = current_time_sec - COOLDOWN_TIME
                events.append({'timestamp': actual_empty_time, 'event': 'Empty'})
                print(f"[{actual_empty_time:.1f}s] СТАТУС: Свободно (подтверждено)")

            # 4. ВИЗУАЛИЗАЦИЯ
            color = (0, 0, 255) if is_occupied else (0, 255, 0)
            cv2.polylines(frame, [polygon], True, color, 3)

            status_text = "OCCUPIED" if is_occupied else "EMPTY"
            # Если стол в процессе "ожидания подтверждения пустоты", добавим таймер
            if is_occupied and not detected_now:
                countdown = max(0, int(COOLDOWN_TIME - time_since_last_seen))
                status_text += f" (Wait: {countdown:.1f}s)"

            cv2.putText(frame, status_text, (points[0][0], points[0][1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Запись и показ
            out.write(frame)
            cv2.imshow('Smart Detection Platform', frame)

            # 5. УПРАВЛЕНИЕ ПЛЕЕРОМ
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):  # Вперед +5 сек
                new_frame = cap.get(cv2.CAP_PROP_POS_FRAMES) + (cap.get(cv2.CAP_PROP_FPS) * 5)
                cap.set(cv2.CAP_PROP_POS_FRAMES, new_frame)
            elif key == ord('a'):  # Назад -5 сек
                new_frame = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES) - (cap.get(cv2.CAP_PROP_FPS) * 5)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, new_frame)


    finally:
        report = save_report(events)
        print("\n" + report)
        cap.release()
        out.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, required=True)
    args = parser.parse_args()
    main(args.video)
