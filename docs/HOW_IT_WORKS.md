# How it works, in my own words

The guide asks for a short explanation in your own words. Answer each question in two or three
sentences, then delete the questions.

1. **The journey of one picture.** What happens between the webcam and the number on the dashboard?
   (Hint: `vision/pipeline.py` lists the steps at the top.)
2. **Class and confidence.** What is the difference? What changes when you move the slider?
3. **Why not YOLO11n?** What did you measure, and which model did you choose instead?
   (Hint: `docs/BENCHMARK.md`.)
4. **Hidden objects.** Why would a simple counter drop to zero when a bottle goes behind a laptop?
   How does `hold_seconds` in `vision/counting.py` fix it?
5. **The 81st object.** What does "pre-trained" mean? What did you train yourself, and why did you
   leave the rest of the model frozen?
6. **What it gets wrong.** Name one real failure you saw, and how you would improve it.
