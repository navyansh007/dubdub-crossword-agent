# Crossword engine: one page

## Key choices

- **The model writes, code builds.** `gpt-oss-120b` finds answers and writes clues. Code chooses the 8 words, places them and validates the grid. Given a fixed list of 8 words, a valid grid existed only about 6% of the time. Given 24 or more to choose from, it always did in my tests.
- **The creator learns a small statistical model.** It predicts who will solve a clue from three things: whether the persona read the story, whether the headlines give the answer away, and how direct the clue is. A Bayesian model suits this because five rounds give only about 120 results.
- **The player is limited by what it is given.** Each persona's prompt holds its own stories and only the headlines of the rest. It runs on a different, smaller model, `gpt-oss-20b`.
- **The news is openly licensed.** AllIndia.news publishes under CC BY 4.0. The Guardian and Indian Express terms forbid this kind of AI use.

## What I rejected

- A single easier/harder dial: it cannot help one persona without moving all three.
- Prompt evolution and fine-tuning: they need far more plays than five rounds give.
- Playing many puzzles and submitting the best: that is luck, not learning. Every submitted play is the first one.

## What the creator learned

It started with no opinion (50% for everything). After five rounds its estimates were 86% for a persona that read the story, 77% when the headlines give the answer, and 27% otherwise. It now mixes those three kinds of word on purpose. It also keeps a short list of clue-writing rules, though I did not test how much those add on their own.

## Did it improve?

- **Training:** personas on target went 2, 1, 1, 2, 3 out of 3. Five different days are too few to prove anything.
- **Fair test:** a trained and an untrained creator made puzzles from the same unseen days. Over three days with three plays each, personas were on target 22 of 27 times when trained and 7 of 27 when untrained. On first plays, which are the ones submitted, it was 8 of 9 against 2 of 9.
- **By day:** the trained creator scored 9, 8 and 5 out of 9. On 1 January the current affairs fan solved 4 words in every play.
- **Caution:** that is three puzzles per creator, and repeat plays of one puzzle are not independent. It is good evidence, not proof.
- **My own changes, outside the loop:** a first training run did not improve (3, 1, 1, 1, 1). I added the headline check and corrected the reviewer's goal, then retrained. In that second run the player twice returned an empty reply, which had scored one persona 0 in round 5. I made it ask again and recomputed from there. Before that fix the run read 2, 1, 1, 2, 1. I changed nothing after seeing the final days.

- **A side effect:** some easy clues became plain definitions, such as "Northeastern Indian state" for ASSAM. They hit the target but are less fun and less tied to the news. I would fix this next by scoring how much each clue depends on the day's story.

## Where the player is unlike a real person

- It remembers every detail of every story it read. People skim and forget.
- It knows far more general trivia than a typical fan, so it solves some words without the news.
- It is poor at counting letters and spelling (it wrote GRAEEM for GRAEME), which people rarely get wrong.
- It never gets bored, so "gave up" is a rule here, not a feeling. The scores say nothing about whether a puzzle is fun.
