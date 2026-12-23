# Three-minute demo script

Research prototype, not a diagnosis. Open https://pd-voice-maazkhan.streamlit.app a few minutes
early: the free host puts the app to sleep, and waking it can take a minute.

## 0:00 The question (25 seconds)

*On screen: Record tab.*

> "Some studies say a computer can hear Parkinson's in a person's voice. I wanted to know how you
> would check a claim like that. So this is not a tool for detecting Parkinson's. It's a tool for
> testing whether a voice score can be trusted."

## 0:25 Record (40 seconds)

*Record one "ahhh" for about four seconds. If the microphone fails, use the sample already loaded.*

> "It measures things like pitch and how steady the voice is, then gives a score from 0 to 1. I show
> a range instead of one number, because 100 versions of the model disagree. Even a computer-made
> sound gets a range from 0.06 to 0.90."

*If the clip is rejected, say: "That's the quality check. A bad recording gets advice, not a score."*

## 1:05 Break it (35 seconds)

*Noise test tab. Slide background noise from "None" to 10 dB.*

> "It's the same voice, and I only added noise. Watch the score move. In my tests, noise at this
> level made the model label 94 percent of healthy people as Parkinson's. It was reacting to the
> room, not to the person."

## 1:40 The main finding (45 seconds)

*Evaluation tab, first chart.*

> "The voice model was right 61 percent of the time, and guessing gets 51. That difference could be
> luck. Then I trained a model that never uses the voice, only things like how long and how loud the
> file is. It got 69 percent. Age alone got 82, because the Parkinson's group was about 20 years older."
>
> "So a model can look like it's detecting a disease when it's really noticing age, or how someone
> was recorded."

## 2:25 What I built, and what's next (35 seconds)

*Scroll to "The same audit on two datasets".*

> "I turned those checks into one script that any researcher can run on their own recordings. On a
> second dataset, reading aloud looked more promising, at 73 percent. But that's only 37 people, and
> the dataset has no ages, so I can't rule age out."
>
> "Next, I'll record myself many times to see whether one person even gets the same score twice."

*Update that last line once the repeat recordings are done.*

## If your mentor asks

| Question | Short answer |
|---|---|
| So does it work? | Not on the vowel data. The voice model isn't clearly better than guessing (p = 0.18). |
| Doesn't 61% mean something? | It could be luck. With shuffled labels, models did as well about 1 time in 5. |
| Did a simpler model help? | No. With 5 measurements it was steadier, but its accuracy fell to 53%. |
| What is balanced accuracy? | The average of how often each group is labelled correctly. Guessing gives 50%. |
| What is a permutation test? | Shuffle the labels, retrain, and count how often luck does as well as the real thing. |
| Why keep speakers separate? | If the same person is in training and testing, the model can recognise them, not the disease. |
| Is the quality check fair? | Not fully. It rejects half the dataset clips, and uneven loudness rejects 14 Parkinson's but 2 healthy clips. |
| What would a good study need? | Many more people, matched ages, the same recording setup for everyone, and a test on new people. |
