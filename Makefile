detect-folder:
    @python detect.py test/ --recursive --conf 0.4 --batch 4

detect-video:
    @python detect.py test/video_test.MOV --show --skip 4
