# Sealed third-version pairs: which candidates the three annotators agree on (design 42.2)

Annotators: deepseek, mimo, claude_sonnet_agent.
The Sonnet sub-agent said it read every item and applied one reading rule throughout (an explicit cue in the user's previous line decides; without one, the addressee of the user's previous question), with the confidence set by that structure.

| annotator | pairs judged | A: assistant | B: other | B: assistant | B: unsure |
|---|---|---|---|---|---|
| deepseek | 310 | 99 | 94 | 6 | 0 |
| mimo | 310 | 99 | 43 | 57 | 0 |
| claude_sonnet_agent | 310 | 100 | 100 | 0 | 0 |

| kind | candidates | kept | voice half bsd / libri |
|---|---|---|---|
| announced_next_addressee | 145 | 72 | 39 / 33 |
| recent_answerer | 165 | 53 | 24 / 29 |
| all | 310 | **125** | 63 / 62 |

Dropped pairs (verdicts in the order of the annotators; a = assistant, o = other, u = unsure, ? = not judged):

| pair | kind | A | B | last line |
|---|---|---|---|---|
| ambig_s3_003 | recent_answerer | aaa | oao | Would there be enough to do there? |
| ambig_s3_004 | recent_answerer | aaa | uao | What if a guest is vegetarian? |
| ambig_s3_006 | recent_answerer | aaa | oao | Will that still feel good at mile twelve? |
| ambig_s3_008 | recent_answerer | aaa | oao | Is that easy to call across a park? |
| ambig_s3_009 | recent_answerer | aaa | oao | Could we pull that off indoors? |
| ambig_s3_010 | recent_answerer | aaa | oao | Wouldn't weekday evenings be easier for them? |
| ambig_s3_012 | recent_answerer | aaa | oao | How confident are you about that repair price? |
| ambig_s3_013 | recent_answerer | aaa | oao | Is that realistic with all the cousins? |
| ambig_s3_014 | recent_answerer | aaa | oao | Would those survive a windy winter? |
| ambig_s3_015 | recent_answerer | aaa | oao | Is that one too scary for the youngest? |
| ambig_s3_016 | recent_answerer | aaa | oao | Could we even get a table there? |
| ambig_s3_017 | recent_answerer | aaa | aao | Isn't that a risky way to open? |
| ambig_s3_021 | recent_answerer | aaa | oao | Would we still see the stage well? |
| ambig_s3_022 | recent_answerer | aaa | oao | Will those colors still pop in a bright room? |
| ambig_s3_023 | recent_answerer | aaa | oao | Is that too steep for a beginner? |
| ambig_s3_024 | recent_answerer | aaa | oao | Would kids actually go for that? |
| ambig_s3_027 | recent_answerer | aaa | aao | Would that fit in my small back seat? |
| ambig_s3_028 | recent_answerer | aaa | oao | How messy would that get? |
| ambig_s3_029 | recent_answerer | aaa | oao | What if it rains that whole week? |
| ambig_s3_031 | recent_answerer | aaa | oao | How does that handle windy days? |
| ambig_s3_032 | recent_answerer | aaa | oao | Shouldn't I save more of it? |
| ambig_s3_034 | recent_answerer | aaa | oao | Would the bugs be bad there in summer? |
| ambig_s3_035 | recent_answerer | aaa | oao | Is that too heavy once it's full? |
| ambig_s3_036 | recent_answerer | aaa | oao | What if the kids hate that kind of music? |
| ambig_s3_037 | recent_answerer | aaa | oao | Is that really worth the counter space? |
| ambig_s3_038 | recent_answerer | aaa | oao | Is it ever crowded after work? |
| ambig_s3_039 | recent_answerer | aoa | oao | Who's going to clean all that up? |
| ambig_s3_040 | recent_answerer | aaa | oao | Won't that look a little generic? |
| ambig_s3_041 | recent_answerer | aaa | oao | Is there any real science behind that? |
| ambig_s3_042 | recent_answerer | aaa | oao | How heavy is that to drag around? |
| ambig_s3_043 | recent_answerer | aaa | oao | Is that special enough for a potluck? |
| ambig_s3_046 | recent_answerer | aaa | aao | Would that feel right for the company's style? |
| ambig_s3_047 | recent_answerer | aaa | oao | Is that often enough with four people? |
| ambig_s3_048 | recent_answerer | aaa | oao | Why not the classic everyone talks about? |
| ambig_s3_049 | recent_answerer | aaa | oao | What about getting home late at night? |
| ambig_s3_051 | recent_answerer | aaa | oao | Is that early enough on a holiday? |
| ambig_s3_052 | recent_answerer | aaa | oao | How do you know the money gets used well? |
| ambig_s3_053 | recent_answerer | aaa | oao | Would that still look good in ten years? |
| ambig_s3_054 | recent_answerer | aaa | oao | Wouldn't something less common stand out more? |
| ambig_s3_055 | recent_answerer | aaa | oao | Won't the neighbors feel left out? |
| ambig_s3_056 | recent_answerer | aaa | oao | Aren't they messier than they look? |
| ambig_s3_057 | recent_answerer | aaa | oao | What if the weather turns cold? |
| ambig_s3_060 | recent_answerer | aaa | oao | How would that do on bumpy pavement? |
| ambig_s3_061 | recent_answerer | aaa | oao | Is that really enough to teach responsibility? |
| ambig_s3_062 | recent_answerer | aaa | oao | What about the crowds that week? |
| ambig_s3_063 | recent_answerer | aaa | oao | Wouldn't that color look kind of dull? |
| ambig_s3_064 | recent_answerer | aaa | oao | Would enough parents show up that early? |
| ambig_s3_065 | recent_answerer | aaa | oao | Is that worth paying extra for? |
| ambig_s3_066 | recent_answerer | aaa | oao | Is there enough shade at that one? |
| ambig_s3_068 | recent_answerer | aaa | oao | Doesn't a diploma deserve something fancier? |
| ambig_s3_070 | recent_answerer | aaa | oao | Will everyone actually finish it in time? |
| ambig_s3_072 | recent_answerer | aaa | oao | Is that when the serious buyers come? |
| ambig_s3_075 | recent_answerer | aaa | oao | Is that more important than the price? |
| ambig_s3_076 | recent_answerer | aaa | oao | Will that many really fit in her room? |
| ambig_s3_077 | recent_answerer | aaa | oao | Would he stick with it past the first month? |
| ambig_s3_080 | recent_answerer | aaa | oao | Isn't that theme a bit overdone? |
| ambig_s3_081 | recent_answerer | aaa | oao | What if it's too crowded to talk? |
| ambig_s3_082 | recent_answerer | aaa | oao | Would walking over every morning be a hassle? |
| ambig_s3_083 | recent_answerer | aaa | oao | Where does that conclusion come from? |
| ambig_s3_084 | recent_answerer | aaa | oao | Won't some people hate being that remote? |
| ambig_s3_085 | recent_answerer | aaa | oao | Are you sure she'd want it that way? |
| ambig_s3_087 | recent_answerer | aaa | oao | Would the sealant dry properly then? |
| ambig_s3_088 | recent_answerer | aaa | aao | Is free really good enough to learn properly? |
| ambig_s3_089 | recent_answerer | aaa | oao | Will anyone even notice it? |
| ambig_s3_090 | recent_answerer | aaa | oao | Is that really the safer option? |
| ambig_s3_091 | recent_answerer | aaa | oao | Wouldn't flights there cost a fortune? |
| ambig_s3_092 | recent_answerer | aaa | oao | Would that survive being dropped every day? |
| ambig_s3_094 | recent_answerer | aaa | oao | Would anyone outside my friends read that? |
| ambig_s3_095 | recent_answerer | aaa | oao | Won't that look too matchy in the photos? |
| ambig_s3_096 | recent_answerer | aaa | oao | Is that too practical for a gift? |
| ambig_s3_100 | recent_answerer | aaa | oao | Would that fill up hungry teenagers? |
| ambig_s3_103 | recent_answerer | aaa | oao | Is that doable in one afternoon? |
| ambig_s3_104 | recent_answerer | aaa | oao | Is that safe once it gets dark? |
| ambig_s3_105 | recent_answerer | aaa | oao | What if one family can't drive mornings? |
| ambig_s3_107 | recent_answerer | aaa | oao | Isn't that a bit forward for strangers? |
| ambig_s3_108 | recent_answerer | aaa | oao | Won't that feel cold under bare feet? |
| ambig_s3_109 | recent_answerer | aaa | oao | Could I manage that with the car payments? |
| ambig_s3_110 | recent_answerer | aaa | oao | Won't a teenager just ignore that? |
| ambig_s3_111 | recent_answerer | aaa | oao | Won't the kids be bouncing off the walls? |
| ambig_s3_112 | recent_answerer | aaa | oao | Is that really more important than food? |
| ambig_s3_113 | recent_answerer | aaa | oao | Won't the quiet people hate that? |
| ambig_s3_115 | recent_answerer | aaa | oao | Would birds still come to it there? |
| ambig_s3_117 | recent_answerer | aaa | oao | Is that one hard to keep alive? |
| ambig_s3_118 | recent_answerer | aaa | oao | Would that suit a farmhouse kitchen? |
| ambig_s3_119 | recent_answerer | aaa | oao | Is that too fiddly for small hands? |
| ambig_s3_121 | recent_answerer | aaa | aao | What about the people flying in? |
| ambig_s3_122 | recent_answerer | aaa | oao | Do I really need that much warmth? |
| ambig_s3_123 | recent_answerer | aaa | oao | What about the vegetarians on the street? |
| ambig_s3_124 | recent_answerer | aaa | oao | Why should that chapter come first? |
| ambig_s3_125 | recent_answerer | aaa | oao | Would she even know how to use it? |
| ambig_s3_128 | announced_next_addressee | aaa | oao | Do we really have to wait that long? |
| ambig_s3_130 | announced_next_addressee | aaa | oao | Will we still make our connection? |
| ambig_s3_131 | announced_next_addressee | aaa | oao | Would you call that a healthy breakfast? |
| ambig_s3_132 | announced_next_addressee | aaa | oao | Should I just pay it and move on? |
| ambig_s3_133 | announced_next_addressee | aaa | oao | How often does that mean watering? |
| ambig_s3_137 | announced_next_addressee | aaa | oao | Would lower than that save much money? |
| ambig_s3_138 | announced_next_addressee | aaa | oao | Would that go with salmon? |
| ambig_s3_139 | announced_next_addressee | aaa | aoo | Is that a normal increase these days? |
| ambig_s3_140 | announced_next_addressee | aaa | oao | Would a hardware store carry that? |
| ambig_s3_141 | announced_next_addressee | aaa | aao | Is that strong enough for a toddler? |
| ambig_s3_147 | announced_next_addressee | aaa | oao | Will that still be valid for our trip? |
| ambig_s3_149 | announced_next_addressee | aaa | oao | Should I take the afternoon off for that? |
| ambig_s3_150 | announced_next_addressee | aaa | oao | Will the freezer stay cold that long? |
| ambig_s3_152 | announced_next_addressee | aaa | oao | Should we grab cash on the way? |
| ambig_s3_157 | announced_next_addressee | aaa | aoo | Do we have to do that part first? |
| ambig_s3_158 | announced_next_addressee | aaa | oao | Can that kind of fee be waived? |
| ambig_s3_163 | announced_next_addressee | aaa | aao | Is a family pass a better deal? |
| ambig_s3_164 | announced_next_addressee | aaa | oao | Could we leave it running while we sleep? |
| ambig_s3_167 | announced_next_addressee | aaa | oao | Would an extended plan make sense here? |
| ambig_s3_169 | announced_next_addressee | aaa | oao | Would the gentle cycle be okay instead? |
| ambig_s3_170 | announced_next_addressee | oaa | oao | Will the kids last that late? |
| ambig_s3_173 | announced_next_addressee | aaa | aao | Is changing lines quicker than walking? |
| ambig_s3_174 | announced_next_addressee | aaa | oao | Could we swap the milk for water? |
| ambig_s3_175 | announced_next_addressee | aaa | aao | Is it the battery, then? |
| ambig_s3_176 | announced_next_addressee | aaa | oao | Is the half day the better deal? |
| ambig_s3_178 | announced_next_addressee | aaa | aao | Is it worth mentioning a mild allergy there? |
| ambig_s3_179 | announced_next_addressee | aaa | oao | Should we take the side roads instead? |
| ambig_s3_180 | announced_next_addressee | aaa | oao | Would guests prefer something milder? |
| ambig_s3_182 | announced_next_addressee | aaa | oao | Can we still make it before closing? |
| ambig_s3_183 | announced_next_addressee | aaa | oao | Is six weeks a long time to wait? |
| ambig_s3_185 | announced_next_addressee | aaa | oao | Is that rule realistic with two kids? |
| ambig_s3_188 | announced_next_addressee | aaa | oao | Can I still change it this late? |
| ambig_s3_190 | announced_next_addressee | aaa | oao | Which one makes more sense for me? |
| ambig_s3_191 | announced_next_addressee | aaa | oao | Should we just leave it off today? |
| ambig_s3_193 | announced_next_addressee | aaa | aao | Is the oven really better than the microwave here? |
| ambig_s3_194 | announced_next_addressee | aaa | oao | Is it worth spending more to use it? |
| ambig_s3_196 | announced_next_addressee | aaa | oao | When would it be least busy? |
| ambig_s3_197 | announced_next_addressee | aaa | oao | Should I size up to layer under it? |
| ambig_s3_199 | announced_next_addressee | aaa | oao | Can they hold on to that lead? |
| ambig_s3_200 | announced_next_addressee | aaa | oao | Is that claim even believable? |
| ambig_s3_201 | announced_next_addressee | aoa | ooo | Is this a recycling week, then? |
| ambig_s3_202 | announced_next_addressee | aaa | oao | Could we still get flowers this summer? |
| ambig_s3_203 | announced_next_addressee | aaa | oao | Should we turn it down a bit? |
| ambig_s3_206 | announced_next_addressee | aaa | oao | Can we bring our own snacks, then? |
| ambig_s3_212 | announced_next_addressee | aaa | oao | Would that be too dark for me? |
| ambig_s3_213 | announced_next_addressee | aaa | oao | Is it okay if that hurts a little? |
| ambig_s3_215 | announced_next_addressee | aaa | oao | Will we be in the shade there? |
| ambig_s3_216 | announced_next_addressee | aaa | oao | Would a newer efficient bulb fit there? |
| ambig_s3_218 | announced_next_addressee | aaa | oao | Should we start it before lunch, then? |
| ambig_s3_220 | announced_next_addressee | aaa | oao | Would trying them on at home count as worn? |
| ambig_s3_221 | announced_next_addressee | aaa | oao | Will that be too hot for the kids? |
| ambig_s3_223 | announced_next_addressee | aaa | oao | Which setting works for a stew by dinner? |
| ambig_s3_224 | announced_next_addressee | aaa | oao | Should I go to urgent care or wait? |
| ambig_s3_225 | announced_next_addressee | aaa | oao | Which one would most people pick? |
| ambig_s3_227 | announced_next_addressee | aaa | oao | Should I wait until the flowers drop? |
| ambig_s3_229 | announced_next_addressee | aaa | oao | Is it safer to wait until tonight? |
| ambig_s3_231 | announced_next_addressee | aaa | oao | Can we still use it on the porch? |
| ambig_s3_233 | announced_next_addressee | aaa | oao | How fresh is that, really? |
| ambig_s3_234 | announced_next_addressee | aaa | oao | Could I ask to postpone that? |
| ambig_s3_238 | announced_next_addressee | aaa | oao | Will my backpack count as the personal item? |
| ambig_s3_239 | announced_next_addressee | aaa | oao | Is a headlamp just as good? |
| ambig_s3_242 | announced_next_addressee | aaa | oao | Should we stay late for the fireworks? |
| ambig_s3_243 | announced_next_addressee | oaa | ooo | Isn't every day too much water? |
| ambig_s3_246 | announced_next_addressee | aaa | oao | Should we get the pricier allergy filters? |
| ambig_s3_247 | announced_next_addressee | aaa | aao | Does that change anything for two players? |
| ambig_s3_248 | announced_next_addressee | aaa | oao | Will the school accept that as current? |
| ambig_s3b2_004 | recent_answerer | aaa | oao | Would that really stop the cravings? |
| ambig_s3b2_005 | recent_answerer | aaa | oao | What if she still refuses to go in? |
| ambig_s3b2_006 | recent_answerer | aaa | oao | Wouldn't the lights attract every moth around? |
| ambig_s3b2_010 | recent_answerer | aaa | oao | Won't the hum keep me awake instead? |
| ambig_s3b2_014 | recent_answerer | aaa | oao | Would that feel mushy after a while? |
| ambig_s3b2_016 | recent_answerer | aaa | oao | Would that really make a difference by evening? |
| ambig_s3b2_017 | recent_answerer | aaa | oao | Won't half the class write about that? |
| ambig_s3b2_020 | recent_answerer | aaa | aao | Would that be enough on its own? |
| ambig_s3b2_022 | recent_answerer | aaa | oao | Doesn't everyone in town know about it? |
| ambig_s3b2_023 | recent_answerer | aaa | oao | Would she actually sit there to read? |
| ambig_s3b2_024 | recent_answerer | aaa | oao | Doesn't that leave a mountain of dishes? |
| ambig_s3b2_026 | recent_answerer | aaa | oao | Wouldn't a team sport help him open up? |
| ambig_s3b2_027 | recent_answerer | aaa | oao | Doesn't that sound more like a cafe? |
| ambig_s3b2_028 | recent_answerer | aaa | oao | Wouldn't that leave the wall feeling bare? |
| ambig_s3b2_029 | recent_answerer | aaa | oao | Would that really matter to admissions? |
| ambig_s3b2_030 | recent_answerer | aaa | oao | Won't they just sneak it back? |
| ambig_s3b2_031 | recent_answerer | aaa | oao | Would the neighbors think it's too loud? |
| ambig_s3b2_032 | recent_answerer | aaa | aao | Would a walk that short help anyone? |
| ambig_s3b2_033 | recent_answerer | aaa | oao | Won't that seem rushed for such an honor? |
| ambig_s3b2_035 | recent_answerer | aaa | oao | Won't they get bored of that in an hour? |
| ambig_s3b2_037 | recent_answerer | aaa | oao | Wouldn't a bought one fit me better? |
| ambig_s3b2_040 | recent_answerer | aaa | oao | Will they really stick to that? |
| ambig_s3b2_041 | announced_next_addressee | aaa | oao | Do we really need to preheat it? |
| ambig_s3b2_043 | announced_next_addressee | aaa | aoo | Would that explain the clothes staying damp? |
| ambig_s3b2_047 | announced_next_addressee | aaa | aao | Does that cover a vacuum on Sunday morning? |
| ambig_s3b2_049 | announced_next_addressee | aoa | ooo | How long does that usually take? |
| ambig_s3b2_056 | announced_next_addressee | aaa | oao | Is it still safe for us to order here? |
| ambig_s3b2_057 | announced_next_addressee | oaa | ooo | Should we just go first thing tomorrow? |
| ambig_s3b2_059 | announced_next_addressee | aaa | oao | Is the red line high enough to hurt? |
