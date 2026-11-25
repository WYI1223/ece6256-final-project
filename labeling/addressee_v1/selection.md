# Second version of the same-words pairs: which candidates the annotators agree on

Annotators: deepseek, mimo, claude_sonnet_agent.

| annotator | pairs judged | A: assistant | B: other | B: assistant | B: unsure |
|---|---|---|---|---|---|
| deepseek | 148 | 99 | 96 | 4 | 0 |
| mimo | 148 | 96 | 63 | 37 | 0 |
| claude_sonnet_agent | 148 | 100 | 100 | 0 | 0 |

| kind | candidates | kept |
|---|---|---|
| announced_next_addressee | 68 | 34 |
| recent_answerer | 80 | 51 |
| all | 148 | **85** |

Dropped pairs (verdicts in the order of the annotators; a = assistant, o = other, u = unsure, ? = not judged yet):

| pair | kind | A | B | last line |
|---|---|---|---|---|
| ambig_c2_009 | recent_answerer | aaa | oao | Is that how you'd do it yourself? |
| ambig_c2_011 | recent_answerer | aaa | oao | Have you thought about the weather? |
| ambig_c2_022 | recent_answerer | aaa | oao | Why would you cut that? |
| ambig_c2_026 | recent_answerer | aaa | oao | What makes that one special? |
| ambig_c2_027 | recent_answerer | aaa | oao | Was it really that bad? |
| ambig_c2_028 | recent_answerer | aaa | oao | Did you check that, or is it a guess? |
| ambig_c2_029 | recent_answerer | aaa | oao | Where did you get that idea? |
| ambig_c2_032 | recent_answerer | aaa | oao | Isn't that too optimistic? |
| ambig_c2_035 | recent_answerer | aaa | oao | Why that long? |
| ambig_c2_037 | recent_answerer | aaa | oao | Do you think that's enough? |
| ambig_c2_038 | recent_answerer | aaa | oao | Did you read it carefully? |
| ambig_c2_039 | recent_answerer | aaa | oao | Is that a serious answer? |
| ambig_c2_040 | recent_answerer | aaa | oao | Would people really go for that? |
| ambig_c2_041 | recent_answerer | aaa | oao | How did you decide that? |
| ambig_c2_042 | recent_answerer | aaa | oao | Why not by person? |
| ambig_c2_043 | recent_answerer | aaa | oao | Are you certain that's wise? |
| ambig_c2_044 | recent_answerer | aaa | oao | Is that really the better way? |
| ambig_c2_046 | announced_next_addressee | aoa | ooo | Does that seem right to you? |
| ambig_c2_047 | announced_next_addressee | aaa | oao | How would you get there? |
| ambig_c2_049 | announced_next_addressee | aaa | oao | How early should I leave? |
| ambig_c2_050 | announced_next_addressee | aaa | oao | What could I use instead of butter? |
| ambig_c2_051 | announced_next_addressee | aaa | oao | What does that mean for us? |
| ambig_c2_052 | announced_next_addressee | aaa | aao | How long will the whole thing take? |
| ambig_c2_053 | announced_next_addressee | aoa | ooo | Which one would you take? |
| ambig_c2_054 | announced_next_addressee | aaa | oao | What's still missing? |
| ambig_c2_055 | announced_next_addressee | aaa | oao | Where would I find one of those? |
| ambig_c2_058 | announced_next_addressee | aaa | oao | Where does the foil go, then? |
| ambig_c2_059 | announced_next_addressee | aaa | aao | What does fasting mean here? |
| ambig_c2_060 | announced_next_addressee | aaa | oao | Which is the better deal? |
| ambig_c2_062 | announced_next_addressee | aaa | aao | Who shouldn't sit together? |
| ambig_c2_063 | announced_next_addressee | aaa | oao | When does it arrive? |
| ambig_c2_065 | announced_next_addressee | aaa | oao | How often should I water it? |
| ambig_c2_066 | announced_next_addressee | aaa | aao | What should I do about it? |
| ambig_c2_067 | announced_next_addressee | aaa | oao | Which screws are the long ones? |
| ambig_c2_068 | announced_next_addressee | oaa | ooo | Is that with the fan on? |
| ambig_c2_071 | announced_next_addressee | aaa | aao | Is it due for a service? |
| ambig_c2_072 | announced_next_addressee | aaa | oao | What's missing from that? |
| ambig_c2_073 | announced_next_addressee | aaa | oao | How much fabric is that? |
| ambig_c2_075 | announced_next_addressee | aaa | oao | Should we still go? |
| ambig_c2_078 | announced_next_addressee | aaa | oao | Does that go with fish? |
| ambig_c2_079 | announced_next_addressee | aaa | oao | Which shop has all of that? |
| ambig_c2_080 | announced_next_addressee | aoa | ooo | What does that tell us? |
| ambig_c2_083 | announced_next_addressee | aaa | aoo | Is that normal? |
| ambig_c2_084 | announced_next_addressee | aaa | oao | Can it go in with the towels? |
| ambig_c2_086 | announced_next_addressee | aaa | oao | How many pizzas is that? |
| ambig_c2_087 | announced_next_addressee | aaa | oao | What should I try first? |
| ambig_c2_088 | announced_next_addressee | aaa | oao | Is it too late to sow now? |
| ambig_c2_095 | recent_answerer | aaa | oao | Why then? |
| ambig_c2_097 | recent_answerer | aaa | oao | Is that what you would give up? |
| ambig_c2_103 | recent_answerer | aaa | oao | Why do you feel that way? |
| ambig_c2_107 | recent_answerer | aaa | oao | Would you say the same for a family? |
| ambig_c2_108 | recent_answerer | aaa | oao | Why would you drop that? |
| ambig_c2_111 | recent_answerer | aaa | oao | Was that your first thought? |
| ambig_c2_114 | recent_answerer | aaa | oao | What do you like about it? |
| ambig_c2_115 | recent_answerer | aaa | oao | Do you think that will work? |
| ambig_c2_116 | recent_answerer | aaa | oao | How certain are you? |
| ambig_c2_117 | recent_answerer | aaa | oao | Why that price? |
| ambig_c2_121 | recent_answerer | aaa | oao | Would you eat that yourself? |
| ambig_c2_124 | recent_answerer | aaa | oao | Do you mean that? |
| ambig_c2_128 | announced_next_addressee | aoa | ooo | Which one do you like? |
| ambig_c2_130 | announced_next_addressee | aaa | oao | What would you wear? |
| ambig_c2_135 | announced_next_addressee | aoa | ooo | Which day would you pick? |
| ambig_c2_138 | announced_next_addressee | aoa | ooo | Would you still go? |
