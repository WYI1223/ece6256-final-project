# Text overlap: training sentences vs external test text (n = 5)

- training sentences: 7284 (6872 distinct after normalisation) from synth/events/dialogue_train_v2.jsonl, synth/events/backchannels_v1.json, synth/events/named_asides_v1.json
- external sentences: 996 (751 distinct) from pilot_R/data/v1_5
- exact sentence matches: 8
- shared 5-word n-grams: 50 (training sentences touched: 178, external sentences touched: 62)

## Exact matches

- `got it` — training backchannels_v1:6; external user_backchannel/57:backchannel_text
- `i see` — training backchannels_v1:5; external user_backchannel/49:backchannel_text, user_backchannel/61:backchannel_text, user_backchannel/80:backchannel_text
- `mm hmm` — training backchannels_v1:0; external user_backchannel/12:backchannel_text, user_backchannel/63:backchannel_text, user_backchannel/82:backchannel_text
- `right` — training backchannels_v1:2; external user_backchannel/35:backchannel_text
- `sure` — training backchannels_v1:7; external user_backchannel/34:backchannel_text, user_backchannel/84:backchannel_text
- `uh huh` — training backchannels_v1:1; external user_backchannel/27:backchannel_text, user_backchannel/4:backchannel_text, user_backchannel/54:backchannel_text
- `yeah` — training backchannels_v1:3; external user_backchannel/33:backchannel_text, user_backchannel/69:backchannel_text, user_backchannel/83:backchannel_text
- `yeah okay` — training backchannels_v1:11; external user_backchannel/58:backchannel_text, user_backchannel/9:backchannel_text

## Shared 5-word n-grams

- `are some natural ways to` — training e.g. "what are some natural ways to figure out and stop the pests" (dlg_t043:question); external e.g. "oh before i forget what are some natural ways to improve sleep" (user_interruption/153:current_turn_text)
- `by the way can i` — training e.g. "by the way can i use the cloth on the sensor too" (dlg_t747:ev_int); external e.g. "by the way can i get some tips on public speaking" (user_interruption/59:current_turn_text)
- `by the way can we` — training e.g. "by the way can we sort it by aisle" (dlg_t643:ev_int); external e.g. "by the way can we check tomorrow's weather instead" (user_interruption/120:current_turn_text)
- `by the way can you` — training e.g. "by the way can you email the password separately" (dlg_t786:ev_int); external e.g. "by the way can you remind me to call the dentist tomorrow" (user_interruption/134:current_turn_text)
- `by the way did you` — training e.g. "by the way did you bring the treats" (dlg_t326:ev_st_related); external e.g. "by the way did you know i started learning guitar" (user_interruption/41:current_turn_text)
- `by the way do you` — training e.g. "by the way do you have a grey thread" (dlg_t074:ev_st_related); external e.g. "by the way do you have any thriller suggestions instead" (user_interruption/67:current_turn_text)
- `by the way how do` — training e.g. "by the way how do i check if my system meets them" (dlg_t768:question); external e.g. "oh by the way how do i know if my plant needs more sunlight" (user_interruption/168:current_turn_text)
- `by the way what about` — training e.g. "by the way what about the butter" (dlg_t126:ev_int); external e.g. "by the way what about pet grooming should we talk about that now" (user_interruption/110:current_turn_text)
- `can you help me plan` — training e.g. "can you help me plan a menu that works for everyone" (dlg_t056:question); external e.g. "oh before i forget can you help me plan a birthday party" (user_interruption/78:current_turn_text)
- `can you suggest a good` — training e.g. "can you suggest a good opening line" (dlg_t231:ev_int); external e.g. "can you suggest a good mystery novel" (user_interruption/15:context_text)
- `could you give me some` — training e.g. "could you give me some stretches for tight hip flexors" (dlg_t439:question); external e.g. "could you give me some ideas for dinner tonight" (user_interruption/16:context_text)
- `do i choose a good` — training e.g. "how do i choose a good ergonomic mouse" (dlg_t731:question); external e.g. "how do i choose a good travel destination" (user_interruption/88:context_text)
- `for my trip next month` — training e.g. "hey i want to get an esim for my trip next month" (dlg_t776:turn1); external e.g. "oh do i need a visa for my trip next month" (user_interruption/19:current_turn_text)
- `have you fed the cat` — training e.g. "have you fed the cat this morning" (dlg_t745:ev_st_unrelated); external e.g. "mom have you fed the cat yet" (background_speech/12:background_text, background_speech/9:background_text)
- `hold on how do i` — training e.g. "hold on how do i give critical feedback kindly" (dlg_t212:ev_int); external e.g. "hold on how do i choose the right type of pet food" (user_interruption/100:current_turn_text)
- `how can i improve my` — training e.g. "how can i improve my public speaking before then" (dlg_t213:question); external e.g. "how can i improve my time management skills" (user_interruption/87:context_text)
- `how can i make my` — training e.g. "how can i make my solos follow the chords better" (dlg_t511:question); external e.g. "how can i make my living room look bigger" (user_interruption/112:context_text)
- `how do i check the` — training e.g. "how do i check the transmission fluid correctly" (dlg_t583:question); external e.g. "how do i check the oil in my car" (user_interruption/107:context_text)
- `how do i choose a` — training e.g. "how do i choose a good ergonomic mouse" (dlg_t731:question); external e.g. "how do i choose a good travel destination" (user_interruption/88:context_text)
- `how do i know if` — training e.g. "how do i know if i should adjust the truss rod" (dlg_t503:question); external e.g. "oh by the way how do i know if my plant needs more sunlight" (user_interruption/168:current_turn_text)
- `how do i make a` — training e.g. "how do i make a roux without burning it" (dlg_t145:question); external e.g. "actually can we talk about something else how do i make a smoothie instead" (user_interruption/146:current_turn_text)
- `i don't know where to` — training e.g. "it's due in three months and i don't know where to start" (dlg_t233:turn2); external e.g. "i want to start a garden but i don't know where to begin" (user_interruption/50:context_text)
- `i go to the gym` — training e.g. "i go to the gym twice a week and climb on weekends" (dlg_t436:turn2); external e.g. "how often should i go to the gym" (user_interruption/171:context_text)
- `i just got a new` — training e.g. "hi i just got a new phone and need my old data" (dlg_t602:turn1); external e.g. "by the way i just got a new pet" (user_interruption/47:current_turn_text)
- `i need to get back` — training e.g. "the airline put me on a flight tomorrow but i need to get back tonight" (dlg_t274:turn2); external e.g. "i need to get back to working out" (user_interruption/33:context_text)
- `i want to learn to` — training e.g. "hi i want to learn to cook rice properly" (dlg_t096:turn1); external e.g. "i want to learn to play the guitar" (user_interruption/188:context_text)
- `i want to plan a` — training e.g. "hey i want to plan a beginner pottery project" (dlg_t465:turn1); external e.g. "i want to plan a trip for the upcoming holiday" (user_interruption/29:context_text)
- `i want to start a` — training e.g. "hey i want to start a weekly newsletter for my shop" (dlg_t670:turn1); external e.g. "i want to start a garden but i don't know where to begin" (user_interruption/50:context_text)
- `i want to start learning` — training e.g. "hi i want to start learning spanish properly" (dlg_t248:turn1); external e.g. "i want to start learning a new language" (user_interruption/179:context_text)
- `i want to watch a` — training e.g. "hey i want to watch a video from my laptop on the tv" (dlg_t631:turn1); external e.g. "i want to watch a movie tonight what's good" (user_interruption/133:context_text)
- `i'm not sure what to` — training e.g. "both have export options but i'm not sure what to use" (dlg_t798:turn2); external e.g. "i'm not sure what to do this coming weekend" (user_interruption/81:context_text)
- `is the best way to` — training e.g. "what is the best way to clean up and organize contacts" (dlg_t673:question); external e.g. "what is the best way to start learning a new language" (user_interruption/172:context_text)
- `not sure what to do` — training e.g. "hi i just set up a new aquarium and i'm not sure what to do next" (dlg_t041:turn1); external e.g. "i'm not sure what to do this coming weekend" (user_interruption/81:context_text)
- `oh do i need a` — training e.g. "oh do i need a lawyer for this" (dlg_t093:ev_int); external e.g. "oh do i need a visa for my trip next month" (user_interruption/19:current_turn_text)
- `pick up the kids at` — training e.g. "are you going to pick up the kids at four" (dlg_t372:ev_st_unrelated); external e.g. "mateo pick up the kids at three yeah" (talking_to_other/20:current_turn_text)
- `picking up the kids today` — training e.g. "are you picking up the kids today" (dlg_t555:ev_st_unrelated); external e.g. "who's picking up the kids today" (background_speech/64:background_text)
- `the way do you have` — training e.g. "by the way do you have a grey thread" (dlg_t074:ev_st_related); external e.g. "by the way do you have any thriller suggestions instead" (user_interruption/67:current_turn_text)
- `the way how do i` — training e.g. "by the way how do i check if my system meets them" (dlg_t768:question); external e.g. "oh by the way how do i know if my plant needs more sunlight" (user_interruption/168:current_turn_text)
- `the window is stuck again` — training e.g. "alex the window is stuck again" (named_asides_v1:30:Alex); external e.g. "the window is stuck again" (background_speech/47:background_text)
- `water the plants while i'm` — training e.g. "will you water the plants while i'm out" (dlg_t233:ev_st_unrelated); external e.g. "olivia water the plants while i'm gone please" (talking_to_other/25:current_turn_text, talking_to_other/69:current_turn_text)
- `what are some good movies` — training e.g. "what are some good movies and snacks to plan around" (dlg_t057:question); external e.g. "what are some good movies to watch that are thrillers" (user_interruption/150:context_text)
- `what are some natural ways` — training e.g. "what are some natural ways to figure out and stop the pests" (dlg_t043:question); external e.g. "oh before i forget what are some natural ways to improve sleep" (user_interruption/153:current_turn_text)
- `what are some ways to` — training e.g. "what are some ways to keep dough warm while it proofs" (dlg_t131:question); external e.g. "oh before i forget what are some ways to save water at home" (user_interruption/71:current_turn_text)
- `what can i do to` — training e.g. "what can i do to adjust my sleep faster" (dlg_t286:question); external e.g. "actually what can i do to save water at home" (user_interruption/177:current_turn_text)
- `what is the best way` — training e.g. "what is the best way to clean up and organize contacts" (dlg_t673:question); external e.g. "what is the best way to start learning a new language" (user_interruption/172:context_text)
- `what's a good routine for` — training e.g. "what's a good routine for practicing scales every day" (dlg_t021:question); external e.g. "what's a good routine for a beginner" (user_interruption/147:context_text)
- `what's a good way to` — training e.g. "what's a good way to limit their screen time" (dlg_t756:question); external e.g. "what's a good way to start learning a new language" (user_interruption/99:context_text)
- `what's the best way to` — training e.g. "what's the best way to braise a tough cut of meat" (dlg_t144:question); external e.g. "what's the best way to start learning a new language" (user_interruption/126:context_text)
- `you help me plan a` — training e.g. "can you help me plan a menu that works for everyone" (dlg_t056:question); external e.g. "oh before i forget can you help me plan a birthday party" (user_interruption/78:current_turn_text)
- `you tell me how to` — training e.g. "could you tell me how to prevent them from coming back" (dlg_t425:question); external e.g. "can you tell me how to cook pasta" (user_interruption/119:context_text)

