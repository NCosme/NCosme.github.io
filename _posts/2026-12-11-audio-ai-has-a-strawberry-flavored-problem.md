---
layout: distill
title: "Part 1: Audio AI has a strawberry flavored problem"
description: "Does audio tokenization preserve meaningful physical structure in sound? Not really."
date: 2026-12-11 09:04:00
tags: audio interpretability
categories: structural-bottlenecks
authors:
  - name: Nicole Cosme-Clifford
    url: "https://nicole-cosme-clifford.com"
toc:
  - name: "Language"
  - name: "Audio"
  - name: "Fun with physics"
  - name: "Do audio models recognize this structure?"
  - name: "Why does this matter?"
  - name: "So, which one happens?"
  - name: "References"
---

*This work is based on my dissertation research, done at Yale. All views are my own.*

In 2024, screenshots of chatbots miscounting the r’s in “strawberry” went viral.

![](/assets/img/posts/strawberry-fig1.png){: style="width: 35%; display: block; margin: 0 auto;"}

Figure 1. Source: <https://www.linkedin.com/posts/emollick_the-strawberry-thing-was-very-funny-but-probably-activity-7503931728810409985-R3Br>

This problem likely has multiple causes, but AI researchers pinned at least part of the blame on tokenization (e.g., Fu et al., 2024; Cosma et al., 2025). Something like this: tokenizing each letter would be prohibitively expensive, because compute cost scales with sequence length, so most models tokenize pieces of words instead. The word “strawberry” is likely represented as a few tokens (something like “st” + “raw” + “berry”), and the model has no explicit variables for the letters inside each token. Therefore, it performs unreliably when asked to do a task that depends on sub-token information.

Other research later complicated this hypothesis in language models (e.g., Kaushal & Mahowald, 2022; Uzan & Pinter, 2025), but I suspect a similar argument holds for physical AI, with consequences for things like generalization and fine-grained task performance. I'm ultimately interested in how AI systems reason about the physical world. They can get there through second-hand knowledge (e.g., concepts from a physics textbook) or first-hand sensory knowledge (e.g., abstractions formed from direct exposure to raw physical data). We have great work on models' second-hand knowledge (e.g., Bisk et al., 2020; Wang et al., 2023; Zhang et al., 2025), but less on whether the encoders that supply first-hand knowledge (vision, audio, tactile, etc.) actually support physical reasoning. As AI systems become more autonomous and superintelligent, that question is increasingly important: we want those systems to relate new first-hand knowledge to existing second-hand knowledge. 

It is also increasingly tricky! We might take plausible audio outputs as evidence that audio encoders support reasoning about audio, but that can be misleading because producing sound and analyzing sound are different skills. E.g., [GPT 6.3 Astra can turn a pure tone into a Queen song](https://x.com/ethanplusai/status/2132153524020502844), which is super cool, but it doesn't tell us much about GPT's ability to encode or reason over real physical data. The model could learn additive synthesis (building complex sounds from pure tones) from a DSP textbook, then put this into practice (i.e., put together math equations and run a synthesizer) without ever having interfaced with real sound. This is second-hand knowledge. Sound analysis from first-hand knowledge is a different ballgame. GPT would need an audio encoder to first turn the sound into something it can reason over. In this case, the encoder is compressing information about the physical world, and the LLM reasons over whatever information survives compression. 

The big question here is: can the encoder figure out how the physical world of sound is structured from sound alone? If the answer is yes, that structure becomes available for the LLM (or a decision model) to reason over. If the answer is no...well, the answer is no. Downstream reasoning over physical structure becomes harder. 

Open generative audio models are a good place to test this. Most are built on a convolutional encoder that turns raw audio into tokens or latents, and this kind of encoder is widely reused across open and closed models. This series will talk about specific encoders, but I don't intend to scapegoat anyone (all of these models are fantastic and came out of difficult, meaningful work). I'm questioning the general assumptions that underlie the default way we encode sound in end-to-end systems. From there, we can find places where the encoders we all take off the shelf are inefficient or not working at all. And perhaps we can make them better. 

Here is a symptom of the general problem. Scaling has dramatically improved output fidelity in generative audio models, but it has not comparably improved our ability to generalize over or manipulate fine-grained audio structure (e.g., changing the pitch of a single note in a piece of generated music from the prompt box alone is still unreliable; most models use post hoc stem separation for fine edits, and even these make broad edits). Nor should it have to. A model can generate convincing audio without learning a representation that makes its fine-grained structure accessible. As above, there are various reasons why this could happen (e.g., training data, interfaces, conditioning), but this series looks at the encoder. Specifically, I ask how well it functions as a tokenizer of raw audio.

Bringing back the strawberry bit, in both text and audio, tokenization chunks data at some level of abstraction, and downstream capabilities are bound by that choice. In text, to my knowledge, the chunk level is generally good enough for models to work well. That is, most of the structure we want to model lives in relationships between chunks or between the larger units those chunks form (fruit spelling being the exception). However, I believe that most meaningful structure in audio data lives below the level at which we chunk, meaning it lives inside the tokens. And if language models seem to struggle with sub-token structure, why wouldn’t audio models?

## Language

We might imagine structure in text data climbing a rough ladder of recurrence. Letters are the bottom rung of the ladder, which means they recur a lot. Short strings of letters (sub-words) recur often but not as often as letters, words less often, phrases less still, and whole texts almost never. That would be copyright infringement. 

To my knowledge, language models mostly tokenize somewhere between the letter and word levels. They do this using algorithms like byte-pair encoding (BPE), which starts with individual characters and repeatedly merges the most frequent adjacent pair into a new token until the vocabulary reaches a predetermined size (Sennrich et al., 2016). This kind of scheme makes sequences shorter, and shorter sequences are cheaper, because attention cost scales with sequence length (Vaswani et al., 2017).

All this is to say that recurrence is built into the tokenization scheme. A token exists because its sequence of characters occurred often enough to be worth merging. This gives us three useful things to say about text tokens:

1.  Each token has a fixed identity corresponding to a particular sequence of letters, so its letters are fully recoverable, in theory.

2.  Tokenizing and embedding are separate steps. The tokenizer fixes the unit (e.g., token 42 is “ing”), and only then does the model learn a high-dimensional vector (an embedding) for it.

3.  Each token recurs across many contexts. That means most of the structure a model needs to learn exists in how tokens relate to one another and combine into larger units. For most tasks, the embedding doesn't need to expose sub-token structure. In the off chance it does, we risk having a “strawberry” problem.

So, text tokenization lets us learn relationships between language units that recur often. In other words, when we learn relationships between tokens, we learn semantic language structure. The two are aligned. This seems like an obvious and unnecessary point until we consider the fact that this kind of alignment probably doesn't happen in audio (if it does, it's minimal).

## Audio

Unlike text models, audio encoders tokenize and embed at the same time. Rather than first deciding what the recurring units are and then learning an embedding for each one, they take a chunk of audio and map it directly to a high-dimensional vector (an *audio token),* ostensibly learning recurrent structure in the process. (Some models then quantize the vector into codes, but not all do, so I take the vector itself as a token for the sake of argument).

The consequential bit is that this mapping happens between the raw input waveform and the latents. Not music notes or phonemes or anything else; just the raw waveform. Each token represents a fixed-length stretch of the input waveform, which means it represents everything happening in that window as a single unit.

Researchers have complained for a while (and rightly so) that because audio events vary in length, and chunk size is fixed, chunking the input waveform often draws boundaries through events or merges them. And it makes dealing with phase tricky (Engel et al., 2020). In other words, chunks generally don't isolate audio events in time. This *is* a problem. But it's not the one I'll take up here, because even if we had variable chunk boundaries, there's a more insidious problem lurking: whole waveform chunks don't really recur meaningfully. To understand why, we need physics.

## Fun with physics

Most things make sound by vibrating. If we pluck a guitar string, for example, it moves back and forth. In acoustic physics, we model that motion as the sum of several pure motions (the string's normal modes). Each mode has its own shape along the string and its own preferred frequency (how many times it oscillates back and forth per second), set by the string's length, tension, material, etc. (Kinsler et al., 2000; Fletcher & Rossing, 1998).

![A string's normal modes, alone and all at once, following one point](/assets/img/posts/strawberry-fig2.png){: style="width: 46%; display: block; margin: 0 auto;"}

*Figure 2. We can model a string's motion as a sum of normal modes. Left: each mode's shape along the string. Right: how one point on the string (the open circle) moves over time under each mode.*

The total vibration of the string then pushes the surrounding air into a pattern of high and low pressure. We call that pattern a *sound wave*. Because the wave carries the total motion of its source (when things remain small and local), its shape reflects the approximate sum of those smaller vibrations, which I will call *frequency components*. Fun fact: this connects to why GPT 6.3 Astra could synthesize Queen from pure tones. 

![Air molecules bunch and spread with the sound wave](/assets/img/posts/strawberry-fig3.png){: style="width: 46%; display: block; margin: 0 auto;"}

*Figure 3. A sound wave in the air. Where the air molecules bunch up, the pressure is high; where they spread out, it is low. The curve underneath measures that pressure, and its shape follows the string's total motion over time in Figure 2.*

To turn a sound wave into a digital audio recording, we capture it with a microphone. First, we record the movement of a diaphragm inside the microphone as the sound wave passes (its position over time traces out the same shape of the sound wave given in Figures 2 and 3). Second, we sample that record (generally, 44,100 times per second) to create a discrete representation of the continuous wave. Whew. I will call this string of numbers the *waveform* representation of a sound wave (sometimes called a time-domain representation).

![Sampling the microphone's motion into a row of numbers](/assets/img/posts/strawberry-fig4.png){: style="width: 56%; display: block; margin: 0 auto;"}

*Figure 4. Sampling. As a sound wave passes, the microphone's diaphragm moves with the air pressure. We sample this record at evenly spaced moments, and each measurement becomes a number. We call the row of numbers a digital sound recording.*

But because each sound wave transmits the shape of its source's motion, which is approximately a sum of frequency components, we can also decompose the waveform representation into these constituent frequency components. And if we track how they change over time, we get a *time-frequency* representation of the sound wave.

So which representation contains meaningful recurring structure? This is a trick question, because they're related, but in general, it's not the first one.

Each sample in the waveform representation is a measurement of air pressure at some moment in time. It may recur, but collections of these samples largely do not. And even if a sample or collection does recur, it has no known semantic meaning, like a letter or word does in text.

What actually recurs is time-frequency structure, which tells us how energy is distributed across the frequency spectrum over some stretch of time, and how this distribution changes over time. This is possible because many different sound-producing bodies actually share patterns of normal modes. So many different sounds can be related in whole or part (part-relations are the important one) by their shared time-frequency structure. Here are some examples.

**Music.** Above, I described the motion of a vibrating guitar string as the sum of several smaller vibrations. But at which frequencies do these vibrations oscillate? The *fundamental frequency* is the string's lowest frequency, and it is set by the physical properties of the string (tension, material, length, etc.). For an ideal string, the remaining frequencies are integer multiples of the fundamental. This pattern is known as the *harmonic series*. For example, when a guitar plays its open A string, it produces components around 110 Hz (the fundamental), 220 Hz, 330 Hz, 440 Hz, and so on.

The important thing is that this structure recurs across different instruments and performance settings. If we hear a guitar and a cello playing the same note, A with a fundamental of 110 Hz, we can generally tell that they're playing the same note, even when other things are sounding. That is, our brains recognize that two time-frequency structures within two different sound waves are approximately the same (Moore, 2012). Figure 5 illustrates. The top two plots have very different waveforms, even though both instruments are playing the same note. The bottom plots show the frequency components present in each waveform along the x-axis, where the height of each bar measures the strength of that component. The heights of the bars differ, which helps us hear that the cello has a different kind of sound than the guitar, but the actual components (the spacing of vertical lines on the x-axis) are the same in both cases. Both notes have the same set of frequency components, just with varying strengths. 

![Same note played by two different instruments](/assets/img/posts/strawberry-fig5.png){: style="width: 46%; display: block; margin: 0 auto;"}

*Figure 5. Two synthesized instruments playing the same note (A, 110 Hz). The waveforms look very different, but the frequencies (the vertical lines in the lower pair of plots) land in the same places: 110 Hz, 220 Hz, 330 Hz, 440 Hz, etc. However, the strengths of those frequencies differ. Synthetic sounds used for clarity.*

The tricky bit is that frequency space is continuous, and real instruments and performances are messy. The frequencies aren't exactly 110, 220, 330 Hz, and so on every time. The guitar might produce a component around 109.5 Hz, while the cello produces one around 110.5 Hz. And these wobble over time. As do their harmonics. But human auditory cognition (downstream of the ear) tolerates these small discrepancies, allowing us to hear the two sounds as instances of the same note.

The ear basically registers sound by frequency along the length of the cochlea (the cochlea is continuous, but auditory scientists often approximate this process with a bank of band-limited filters; Patterson et al., 1992; Moore, 2012). Downstream systems, like the brain, may then register similar patterns in this continuous representation as instances of the same thing. Perception researchers debate how much of that work is driven bottom-up by the signal and how much is top-down, from memory and expectation (Bregman, 1990). But either way, sound gets into the body through the ear. And the ear keeps sound's recurring internal structure available, which means the brain can, hypothetically, recognize that recurrent structure as such.

Perhaps it makes sense, then, that computational musicologists and music cognition researchers often model musical features like notes and chords as patterns of relationships among frequency components that approximately recur across different sounds. It is an imperfect approximation, but it lets us grab some kind of real structure in the physical wave that connects to perceptual meaning.

**Speech.** In the music example, recurring structure comes from reliable relationships between frequency components. But it can also come from the way a sound source shapes the relative strength of those components. This is especially important in speech.

As air passes through the vocal tract, the throat and mouth resonate more strongly at some frequencies than others. The vocal tract therefore acts like a filter, amplifying components near its resonances and attenuating others. These resonances create broad peaks in the sound's frequency spectrum called *formants (Fant, 1960)*.

For example, when someone says a vowel, their vocal folds produce a series of frequency components determined by the pitch at which they say the vowel. The vocal tract then amplifies some of those components, depending on how close they are to its resonances. The resulting formant pattern helps us distinguish one vowel from another, just as component strengths help us distinguish a cello from a guitar.

![Same voice, different vowels](/assets/img/posts/strawberry-fig6.png){: style="width: 46%; display: block; margin: 0 auto;"}

*Figure 6. The same voice saying two different vowels. To my knowledge, each person's vocal folds set the harmonics (vertical grey lines), which are the same in both graphs. The vocal tract sets the formants (orange curve), which move. The proportion between formants changes with the vowel. Synthetic sounds used for clarity.*

Formant frequencies vary between speakers. A child and an adult saying the same vowel, for example, will generally have different formant frequencies because their vocal tracts are different sizes (Peterson & Barney, 1952). So this is also a fuzzy science. But the overall pattern of formants, including their relative positions, is consistent enough for the brain (downstream of the ear) to recognize the same vowel across different voices and pitches. Even when other people are talking.

![Different voices, same vowel](/assets/img/posts/strawberry-fig7.png){: style="width: 46%; display: block; margin: 0 auto;"}

*Figure 7. Two different voices saying the same vowel. Because they are different voices, they have different harmonics (vertical grey lines). The higher voice's harmonics are spaced farther apart and its formants sit a little higher, but the formants' proportions stay about the same. Synthetic sounds used for clarity.*

**Noise.** The two examples above involve pitched sounds, which have relatively stable harmonic structure. But many sounds have no stable harmonic series at all: rain, wind, applause, or the way a good Brooklyn pizza crust crackles when you slice it. These sounds still contain energy across the frequency spectrum, but their individual frequency components fluctuate unpredictably. What recurs is the broader pattern: which frequency regions tend to carry energy, and how does that energy change over time? Wind, for example, often produces a low-frequency rumble that swells and recedes, while a crackling crust produces brief, sharp bursts of high-frequency energy.

Across all three examples, then, we can find meaningful recurring structure in the time-frequency organization of sound. This isn't the only kind of structure we can find (the above examples are not perfect or exhaustive). However, it is important enough that many people talk about it. In auditory neuroscience, for example, time-frequency patterns are often called *spectrotemporal regularities* (e.g., Singh & Theunissen, 2003; Theunissen & Elie, 2014). As above, they're messy, not identical from one instance to the next. But they describe families of physical acoustic patterns that vary within some small tolerance around a shared average structure, and this makes them recurrent enough to be meaningful to a downstream system, which may relate them as instances of the same thing (as explained above).

In fact, most standard audio analysis tools are built to find spectrotemporal regularities. Spectrograms ask how energy is spread across frequency over time. Pitch trackers look for periodicity (e.g., de Cheveigné & Kawahara, 2002). Speech systems have long summarized the spectral shape that formants create (e.g., Davis & Mermelstein, 1980). And as above, human auditory processing materializes perceptual features like pitch and timbre in response to spectrotemporal patterns in sound. So this is nothing new. Physicists and engineers have leaned on time-frequency structure for a long time because it’s physically recurrent and perceptually meaningful. That said, this is all easier when the structure to be found is the only thing in the sound wave (e.g., a solo voice), and harder when it is not (e.g., multiple instruments, multiple voices at a cocktail party).

## Do audio models recognize recurring time-frequency structure?

This suggests a logical requirement for an audio encoder, and one that echoes a long line of work arguing for building frequency structure into audio models (recent neural models in this lineage: Engel et al., 2020; Ravanelli & Bengio, 2018; Zeghidour et al., 2021). To support tasks like generalization and control over recurrent physical structure, it should ideally make that structure accessible to downstream reasoning. By this, I mean that an audio model should give that structure a stable direction in its latent space, somehow. A downstream model that reads latents could then reason over that structure to relate instances of the same kind of thing, like I assume the brain does. For example, it might infer pitch from patterns of harmonic relationships, distinguish vowels or timbres from patterns in the relative strength of frequency components, or identify textures from how energy across frequency regions changes over time. All of these patterns would be accessible within the same representation.

And this is exactly what modern audio models do, right? Not quite.

Most popular neural audio codecs (e.g., EnCodec, DAC, SoundStream, Mimi, etc.) and many end-to-end audio models tokenize directly in the waveform domain (Zeghidour et al., 2022; Défossez et al., 2022; Kumar et al., 2023; Défossez et al., 2024). (Models that start from spectrograms are a different case, and out of scope here.) They ingest chunks of raw audio and map each chunk to a latent vector, which is then passed downstream as an audio token. Unlike text tokenizers, which explicitly select recurring units, these encoders divide the signal into chunks of fixed duration. But a chunk bundles everything sounding in its window, so whole chunks don't recur in any useful sense. Single frequency components recur across many sounds, and notes recur fairly often, but a particular set of instruments playing particular notes in a particular room almost never comes back with the same waveform.

The reusable structure, therefore, lies inside the chunk. This is less of a problem when one thing sounds alone, because the token and the thing are basically the same. However, it can be a big problem when several things sound at once, which is most of the time in real audio. Then the parts we care about are buried inside a mixture the encoder may never have seen before. If downstream tasks depend on those parts, the encoder must find some way to make them accessible (i.e., stably represented in latent space). If it can't, audio models may have a strawberry problem.

## Why does this matter?

Because the tasks we want to do next (finer control, better generalization, more pizza) require that models reliably reach the recurring structure those tasks depend on. (Maybe not the pizza, unless humanoids run pizzerias and need to take phone orders. Then pizza.) Audio encoders are increasingly reused as general-purpose front ends for non-generative models, which means they’re increasingly asked to support tasks their representations weren’t built for. This is both a safety problem and a capability problem, and it is especially relevant in the burgeoning age of embodied intelligence. What's more, it is not exclusive to audio (my future interests lie in exploring this problem for tactile encoders). A downstream model trained on the tokens physical sensory encoders spit out will learn over whatever those tokens make available.

We don't need that model to recognize some note as A, or some sound as a specific vowel. But we do need it to recognize the physical regularities that make fine-grained generalization and control possible. (In the same way as humans do not need to name a note to be able to tell that a guitar and a cello are playing the same note). I'll borrow a phrase from Kant and Foucault: we need the encoder to provide the _conditions of possibility_ (Kant, 1781/1998; Foucault, 1966/1970).

But if the tokens encode whole moments of sound without also providing a reliable way to access the recurring bits of structure inside those moments, then the burden of feature recovery shifts to downstream models. They would have to somehow tease out the recurring structure in the tokens, one step removed from the raw audio where the structure actually exists. That’s hard, maybe impossible, and my hunch is that it's also unnecessarily expensive if reconstruction/generation isn’t the goal.

Now, one can easily argue that convolutional audio encoders (currently SOTA) are designed to handle exactly this problem. They are typically built from stacks of one-dimensional convolutional filters. The first layer operates directly on the raw waveform, and later layers operate on its outputs, but each filtering step has some effect on the frequency content of what passes through it. We call this effect a *frequency response*: it passes some frequencies and attenuates others. So, a bank of these filters tuned to specific parts of the frequency spectrum could, in theory, isolate narrow frequency regions that each localize all the fuzzy variants of one component (e.g., 440 Hz). Or perhaps each filter could isolate multiple components at once. Time-frequency structure could also stabilize via a combination of channels (a direction in the high-dimensional latent activation space), which is, perhaps, the most likely option. Either way, convolutional filtering may save the model from strawberry-flavored demise.

Except that I don't think it does. 

My research leads me to believe that many SOTA audio models encode whole moments of sound without giving recurring sub-token structure stable directions. Audio interpretability researchers have started to circle around this issue, but to my knowledge, it is still a fuzzy problem (e.g., Sadok et al., 2025; Ye et al., 2025; Vigneaux & Cole, 2026; Torres et al., 2025; Hawley & Tackett, 2024). 

The next post in this series shows that three state-of-the-art encoders do not give sub-token acoustic structures context-independent directions; those structures are only represented implicitly, in context-dependent chunks. The post after that offers a reason why: randomly initialized versions of most encoders I tested actually do give recurring acoustic structure stable directions, and training undoes this (ironically, owing to nonlinearities that are supposed to help bring out structure). The final two posts suggest one way to recover some of that structure in trained models, and implications for physical AI domains other than audio.

I'm gonna go make some strawberry jam.

*Claude helped edit grammar and make figures for this post.*

## References

- Bisk, Y., Zellers, R., Le Bras, R., Gao, J., & Choi, Y. (2020). PIQA: Reasoning about physical commonsense in natural language. Proceedings of the AAAI Conference on Artificial Intelligence, 34(05), 7432–7439. https://doi.org/10.1609/aaai.v34i05.6239

- Bregman, A. S. (1990). *Auditory Scene Analysis: The Perceptual Organization of Sound.* MIT Press.

- Cherry, E. C. (1953). Some experiments on the recognition of speech, with one and with two ears. *Journal of the Acoustical Society of America*, 25(5), 975–979.

- Cornell, S., Boeddeker, C., Park, T., Huang, H., Raj, D., Wiesner, M., Masuyama, Y., Chang, X., Wang, Z.-Q., Squartini, S., Garcia, P., & Watanabe, S. (2026). Recent trends in distant conversational speech recognition: A review of CHiME-7 and 8 DASR challenges. *Computer Speech & Language*, 97, 101901. [doi:10.1016/j.csl.2025.101901](https://doi.org/10.1016/j.csl.2025.101901)

- Cosma, A., Ruseti, S., Radoi, E., & Dascalu, M. (2025). The strawberry problem: Emergence of character-level understanding in tokenized language models. [arXiv:2505.14172](https://arxiv.org/abs/2505.14172)

- Davis, S., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 28(4), 357–366.

- de Cheveigné, A., & Kawahara, H. (2002). YIN, a fundamental frequency estimator for speech and music. *Journal of the Acoustical Society of America*, 111(4), 1917–1930.

- Défossez, A., Copet, J., Synnaeve, G., & Adi, Y. (2022). High fidelity neural audio compression (EnCodec). [arXiv:2210.13438](https://arxiv.org/abs/2210.13438)

- Défossez, A., Mazaré, L., Orsini, M., Royer, A., Pérez, P., Jégou, H., Grave, E., & Zeghidour, N. (2024). Moshi: A speech-text foundation model for real-time dialogue (Mimi codec). [arXiv:2410.00037](https://arxiv.org/abs/2410.00037)

- Engel, J., Hantrakul, L., Gu, C., & Roberts, A. (2020). DDSP: Differentiable digital signal processing. *ICLR*. [arXiv:2001.04643](https://arxiv.org/abs/2001.04643)

- Fant, G. (1960). *Acoustic Theory of Speech Production.* Mouton.

- Fletcher, N. H., & Rossing, T. D. (1998). *The Physics of Musical Instruments* (2nd ed.). Springer.

- Foucault, M. (1970). The order of things: An archaeology of the human sciences. Pantheon Books. (Original work published 1966)

- Fu, T., Ferrando, R., Conde, J., Arriaga, C., & Reviriego, P. (2024). Why do large language models (LLMs) struggle to count letters? [arXiv:2412.18626](https://arxiv.org/abs/2412.18626)

- Hawley, S. H., & Tackett, A. R. (2024). Operational latent spaces. [arXiv:2406.02699](https://arxiv.org/abs/2406.02699)

- He, X., & Whitehill, J. (2025). Survey of end-to-end multi-speaker automatic speech recognition for monaural audio. [arXiv:2505.10975](https://arxiv.org/abs/2505.10975)

- Kant, I. (1998). Critique of pure reason (P. Guyer & A. W. Wood, Trans.). Cambridge University Press. (Original work published 1781)

- Kaushal, A., & Mahowald, K. (2022). What do tokens know about their characters and how do they know it? *NAACL*. [arXiv:2206.02608](https://arxiv.org/abs/2206.02608)

- Kinsler, L. E., Frey, A. R., Coppens, A. B., & Sanders, J. V. (2000). *Fundamentals of Acoustics* (4th ed.). Wiley.

- Kumar, R., Seetharaman, P., Luebs, A., Kumar, I., & Kumar, K. (2023). High-fidelity audio compression with improved RVQGAN (DAC). *NeurIPS*. [arXiv:2306.06546](https://arxiv.org/abs/2306.06546)

- McDermott, J. H., & Simoncelli, E. P. (2011). Sound texture perception via statistics of the auditory periphery. *Neuron*, 71(5), 926–940.

- Moore, B. C. J. (2012). *An Introduction to the Psychology of Hearing* (6th ed.). Brill.

- Müller, M. (2015). *Fundamentals of Music Processing.* Springer.

- Patterson, R. D., Robinson, K., Holdsworth, J., McKeown, D., Zhang, C., & Allerhand, M. (1992). Complex sounds and auditory images. In *Auditory Physiology and Perception* (pp. 429–446). Pergamon.

- Peterson, G. E., & Barney, H. L. (1952). Control methods used in a study of the vowels. *Journal of the Acoustical Society of America*, 24(2), 175–184.

- Ravanelli, M., & Bengio, Y. (2018). Speaker recognition from raw waveform with SincNet. *IEEE SLT*. [arXiv:1808.00158](https://arxiv.org/abs/1808.00158)

- Sadok, S., Hauret, J., & Bavu, É. (2025). Bringing interpretability to neural audio codecs. *Interspeech*. [arXiv:2506.04492](https://arxiv.org/abs/2506.04492)

- Sennrich, R., Haddow, B., & Birch, A. (2016). Neural machine translation of rare words with subword units. *ACL*. [arXiv:1508.07909](https://arxiv.org/abs/1508.07909)

- Singh, N. C., & Theunissen, F. E. (2003). Modulation spectra of natural sounds and ethological theories of auditory processing. *Journal of the Acoustical Society of America*, 114(6), 3394–3411.

- Terhardt, E. (1974). Pitch, consonance, and harmony. *Journal of the Acoustical Society of America*, 55(5), 1061–1069.

- Theunissen, F. E., & Elie, J. E. (2014). Neural processing of natural sounds. *Nature Reviews Neuroscience*, 15, 355–366.

- Torres, B., Moussallam, M., & Meseguer-Brocal, G. (2025). Learning linearity in audio consistency autoencoders via implicit regularization. [arXiv:2510.23530](https://arxiv.org/abs/2510.23530)

- Uzan, O., & Pinter, Y. (2025). CharBench: Evaluating the role of tokenization in character-level tasks. [arXiv:2508.02591](https://arxiv.org/abs/2508.02591)

- Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)

- Vigneaux, J. P., & Cole, J. (2026). Probing neural audio codecs for distinctions among English nuclear tunes. [arXiv:2603.14035](https://arxiv.org/abs/2603.14035)

- Wang, Y. R., Duan, J., Fox, D., & Srinivasa, S. (2023). NEWTON: Are large language models capable of physical reasoning? In Findings of the Association for Computational Linguistics: EMNLP 2023 (pp. 9743–9758). Association for Computational Linguistics. https://doi.org/10.18653/v1/2023.findings-emnlp.652

- Ye, Z., Sun, P., Lei, J., Lin, H., Tan, X., Dai, Z., Kong, Q., Chen, J., Pan, J., Liu, Q., Guo, Y., & Xue, W. (2025). Codec does matter: Exploring the semantic shortcoming of codec for audio language model. *AAAI*. [arXiv:2408.17175](https://arxiv.org/abs/2408.17175)

- Zeghidour, N., Luebs, A., Omran, A., Skoglund, J., & Tagliasacchi, M. (2022). SoundStream: An end-to-end neural audio codec. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 30, 495–507. [arXiv:2107.03312](https://arxiv.org/abs/2107.03312)

- Zeghidour, N., Teboul, O., de Chaumont Quitry, F., & Tagliasacchi, M. (2021). LEAF: A learnable frontend for audio classification. *ICLR*. [arXiv:2101.08596](https://arxiv.org/abs/2101.08596)
  
- Zhang, X., Dong, Y., Wu, Y., Huang, J., Jia, C., Fernando, B., Shou, M. Z., Zhang, L., & Liu, J. (2025). PhysReason: A comprehensive benchmark towards physics-based reasoning. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) (pp. 16593–16615). Association for Computational Linguistics. https://doi.org/10.18653/v1/2025.acl-long.811
