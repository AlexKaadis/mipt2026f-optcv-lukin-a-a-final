# Восстановление изображений Прокудина-Горского

## Отчёты по выполненным задачам

1. [Восстановление цветных изображений](reports/reconstruction_report/reconstruction_report.md)
2. [Оценка параметров геометрических преобразований](reports/alignment_report/alignment_report.md)
3. [Синтетическая разметка особых точек](reports/synthetic_points_report/synthetic_points_report.md)

## Реализация

- `prokudin_gorsky_generator.py` — генерация синтетических сканов.
- `prokudin_gorsky_alignment_new.py` — оценка геометрических преобразований по особым точкам.
- `prokudin_gorsky_synthetic_points.py` — автоматическая синтетическая разметка.
- `prokudin_gorsky_reconstruction1.py` — восстановление цветных изображений.
- `prokudin_gorsky_apply_gt.py` — применение найденных GT-параметров.
