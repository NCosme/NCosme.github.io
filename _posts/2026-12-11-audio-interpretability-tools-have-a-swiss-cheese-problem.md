---
layout: distill
title: "Part 2: Audio interpretability tools have a swiss cheese problem"
description: "Trained audio encoders register sub-token structure (the latent changes when a component changes) but don’t encode it: a component like A440 has no consistent direction a downstream model can reuse across contexts."
date: 2026-12-11 09:03:00
tags: audio interpretability
categories: structural-bottlenecks
authors:
  - name: Nicole Cosme-Clifford
    url: "https://nicole-cosme-clifford.com"
    affiliations:
      name: Yale University
toc:
  - name: "The pitch paradox"
  - name: "Registering vs encoding"
  - name: "Walking the walk"
  - name: "Conclusion"
  - name: "References"
---

*This work is based on my dissertation research, done at Yale. All views are my own.*

The first post in this series argued that much of the meaningful recurring structure in audio is spectrotemporal. I.e., it lives in the relationships between frequencies and how they change over time. But audio encoders tokenize in the time domain, which means that each token summarizes all the acoustic structure in a short stretch of audio. Therefore, the structure we care about lives inside each token. For this structure to be useful downstream, the encoder has to expose it in a consistent, reusable way. Otherwise, we risk having a strawberry problem.

The encoder's final layer is a bank of convolutional filters. Each filter produces a sequence of numbers over time, called a *channel*. At each time step, one number from every channel is collected into a high-dimensional vector, which I call an *audio token*. So each token is a list of numbers, one for each output channel, representing a short chunk of waveform.

The question is whether recurring acoustic features have consistent directions within the high-dimensional latent space in which these vectors live. Spoiler alert: I haven't found evidence for this; only evidence to the contrary. This post is about how the tools we typically use to find these directions have lots of holes that make them hard to trust.

## The pitch paradox

Here's a paradox to kick things off, featuring the audio codec DAC (Kumar et al., 2023). Suppose we feed DAC one pure tone at a time, where a pure tone is a synthesized sinusoid at a single frequency. As we change that frequency, the encoder's output (the stream of latent vectors it produces) changes too. And it's surprisingly sensitive to small shifts. For example, when I shift the frequency by just 0.1 Hz, DAC's tokens change in 94% of frames. Good job, DAC. It clearly registers that something changed. It gets a cookie.

But now let's put that same tone into a mixture with other tones. We repeat the shift and ask a small model, trained on the resulting changes in DAC's tokens, to identify which sinusoid in the mixture moved. It gets the answer right only about as often as random guessing (16%). This is not terribly surprising, because 0.1 Hz is a very small delta. However, even as we scale the delta large enough that the change should be obvious, the second model still only performs about as well as random chance. It...doesn't get a cookie?

DAC is highly sensitive to even a tiny frequency change when the tone is isolated (i.e., it knows something changes), but the probe results suggest that it can't tell us what changed when the tone is part of a mixture (or else, something is wrong with the probe). How can DAC be both hypersensitive and blind to frequency shifts?

The answer has less to do with the model and more to do with the way we test the model. Both tests above are common in audio interpretability, and they tend to provide evidence for the same kind of point about features the latent space, but they actually measure very different things. The first test above asks whether a change in frequency affects the representation broadly. It does. The second asks whether the representation makes that change identifiable and reusable, even when other sounds are present. It does not. Something changes, but the model does not seem to know what.

We depend on tests like these to help us understand what an audio model makes knowable about sound, but all of them have serious blind spots (as any test will). If we stack tests with the same blind spots, we'll have a swiss cheese problem (after Reason's Swiss cheese model of accidents, which has recently been adopted by AI interpretability researchers; Reason, 2000), where like holes in slices of swiss cheese, all of the blind spots line up, and we have a delicious but troublesome failure mode.

To try and shuffle the deck of slices, I've been teasing apart the distinction between what it means for an audio encoder to register a change or a feature vs. encoding it. My thoughts are always evolving on this, so some of this may change in the future, but for now, hopefully this is useful to others thinking about the same thing.

## Registering vs encoding

As explained in Post 1, I take an audio token to be the latent vector the encoder produces (since not all models quantize). A token, then, is a vector. It has one dimension for each output channel of the encoder. We can also think of this geometrically. In this view, the output channels form axes and each token lives somewhere in the space defined by these axes. I will call this point the token's *address*. For example, if the token were a vector of two numbers, it might look like a point on a map. Its position is determined by its value along each dimension: how far east, and how far north?

![A token with two numbers, and the same token as a point on a map](/assets/img/posts/swiss-cheese-fig1.png){: style="width: 65%; display: block; margin: 0 auto;"}

*Figure 1. A token with two numbers is a point on a map. A real token has hundreds of numbers, so hundreds of directions.*

Most codecs and models have tokens with many numbers, meaning their latent spaces are high-dimensional (e.g., DAC's tokens have 1,024 numbers, so each one is a point in a space with 1,024 directions). A high-dimensional space is much harder to visualize than a 2D space, but in both cases, every token lands somewhere in the space, and tokens with similar values land near one another.

As we get more and more tokens, then, their addresses trace out neighborhoods. Eventually, they make a high-dimensional city. Every chunk of sound the encoder processes becomes a token that lands in its own house in the city, in a neighborhood of tokens the encoder deems similar (although similarity is a tricky word here, as I'll show later). When the sound changes, the token changes, and we update the address. There are at least two meaningful questions we can ask about this change of address process, which the tests above demonstrate.

### Does the encoder register the change?

If we shift just one frequency from one chunk to the next, does the token move to a new house? That's what the first experiment tested. And the answer was yes: shift a pure tone by just 0.1 Hz, and DAC's token position in the latent space changes in 94% of frames. So, the encoder is sensitive to the change. I call this *registering*.

But a change in location only tells us that something changed. It doesn't tell us what changed or how it changed. For that, we need to know where the changed mixture landed in the high-dimensional city and how we got to that mixture from the previous one.

Since almost all sounds I tested had their own house address in the latent space (not surprising, since the latent is continuous), the addresses are not reusable. I focus instead on the directions that take us between addresses. These directions should be reusable when the same feature is added. I.e., recurrent directions in high-dimensional latent space should track recurrent features in the physical signal. When this happens for a given feature, I say the feature is *encoded*. In general, I think encoding is more useful than registering, especially for downstream tasks that must reason over the features encoded by the directions.

**Does the encoder give the feature a reusable direction in the high-dim city?**

To test this question, let's construct the city. Every audio token, whether pure tone or mixture, has its own house. Let's say that the token for total silence lives in a house at the town center (the star in Figure 2) because we need a point of comparison. And let's also say that pure tones (sounds with one frequency component) live scattered around the town center in their respective houses (circles in Figure 2).

![Pure tones around the town center](/assets/img/posts/swiss-cheese-fig2.png){: style="width: 48%; display: block; margin: 0 auto;"}

*Figure 2. Silence lives at the town center, and each pure tone lives in its own house around it. The walk from the town center to a tone's house (grey lines; orange for the 440 Hz tone) is that tone's set of walking directions. Schematic.*

Now that we have the houses placed, we can consider how we might get from the town center to one of these pure tone houses. Adding energy at some frequency to silence (which is all a pure tone is) just means walking from the town center to that tone's house. For example, say the red circle in the diagram represents the house for a pure tone at 440 Hz. The red arrow represents the walk from the town center to this tone's house; the shift from silence to energy at 440 Hz. The nice part is that this walk gives us a control direction for the tone: in theory, if we want to add 440 Hz to some other token, we just walk in the same direction from that other token's house.

Language researchers have been asking about a similar theory for over a decade. It started with the observation that, in word embeddings, *king* − *man* + *woman* ≈ *queen* (Mikolov et al., 2013), and grew into the linear representation hypothesis. This says that if language features are encoded as directions in activation space, then any activation may be explained roughly as a sum of them (Park et al., 2024).

In language, nothing in the data forces this linear structure, so the theory has its problems. But audio is different. Post 1 showed that audio signals are nicely approximated as linear sums of frequency components. So in theory, a system could learn recurring directions that represent frequency components. Indeed, this is how a linear system would work.

However, while physics guarantees that we can model the signal as a linear sum, it does not guarantee that the encoder finds that model. In fact, the encoders we care about are deliberately nonlinear. So, we cannot assume they build a mixture token by walking the reliable directions that encode its parts. Rather, each chunk of sound gets a token, which has a house in latent space, and it's unclear how we get from one house to the next.

So instead of assuming the walk, we have to retrace the encoder's steps, top-down. Say we take each pure tone in Figure 2, add 440 Hz to the actual sound, and encode the result. Now we have tokens for a set of pure tones (grey circles in Figure 3) and a set of mixtures (red dots in Figure 3). But we don't know how they're connected.

If we subtract the original tone's house from the mixture's house, we get the direction the encoder actually took when 440 Hz joined the party. Figure 3 shows these directions as red arrows. One of two things can happen. Either the arrow points the same way with the same magnitude every time (i.e., the same direction), no matter which pure tone we started from (right side of Figure 3), or it changes orientation and scale with the starting tone (left side). In the first case, 440 Hz has a stable, context-independent direction: one reusable instruction that works everywhere, and that no other tone shares. Both conditions are necessary. In the second case, the direction is context-dependent. The catch is that we can't tell which case we're in from the tone alone. We can only tell after subtracting.

![Adding energy at 440 Hz to different pure tones, around the town center](/assets/img/posts/swiss-cheese-fig3.png){: style="width: 65%; display: block; margin: 0 auto;"}

*Figure 3. Adding energy at 440 Hz to different pure tones. Each pure tone's house is a walk from the town center (silence). Left: adding energy at 440 Hz takes a different walk from each house. Right: it takes the same walk every time, matching the walk from the town center to the pure tone at 440 Hz. Schematic.*

Why does this matter? If 440 Hz has one stable direction, we always know where adding it will take us, and we can walk back the other way to take it out. More importantly, this means a downstream model can learn that direction once and reuse it, which is a necessary (though not sufficient) condition for generalizing over (or controlling) time-frequency features in audio data.

Much of the recent interpretability work on audio models looks for these directions by feeding models pure tones and assuming the associated direction holds up in mixtures. For example, we might feed the model a 110 Hz sine wave, then 220 Hz, then 440 Hz, and so on, and train a linear probe (Alain & Bengio, 2016) to tell the tones apart based on the resulting audio tokens. Or rather than probing the tokens directly, we might first train a sparse autoencoder (the second model in the opening exercise; Cunningham et al., 2023; Bricken et al., 2023) on them and probe its features instead. Either way, the probes do the job we asked them to do, which is to return some set of directions where we might find each tone. Indeed, when we do this with trained encoders, each pure tone tends to get its own direction, every time.

In a way, this is a logical approach. To find out whether something has a reliable home, you isolate it and ask where it lives. But there's a hole in the cheese here. A probe is just a search, and any search necessarily returns some result. When the input is a pure tone, the tone is the whole signal. So, does the probe find the direction of the tone or of the whole signal? Is the direction context-dependent or context-independent? It's impossible to say. To answer either question, we also need to test the tone in mixtures.

This kinda backtracks the logic of the linear probe approach, but it makes sense. For generalization or fine control, the direction has to hold up in mixtures too. In fact, it's even more important. That is, 110 Hz needs to take the same walk whether it's sounding alone, in a chord, or in heavy noise. A context-independent direction.

The second experiment above tested this stable direction hypothesis––given a mixture of six tones, could a small model identify which one had shifted? It performed about as well as random guessing. DAC registered the change, but its representation didn't make clear which component had changed, so our trained SAE could not produce a reliable answer. Likewise, when we test for context-invariant directions, things get a lot fuzzier than most audio interpretability literature suggests.

## Walking the walk

I ran a suite of tests on this idea, across three popular encoders (DAC, EnCodec and Stable Audio Open; Kumar et al., 2023; Défossez et al., 2022; Evans et al., 2024), and they all suggest that most time-frequency features have context-dependent directions. I've included results from three tests below.

*Q1: what walk does each pure tone take from the town center?* I generate a set of pure tones. Then, I run each through the trained encoders. For each encoder, I measure the walk from silence's house to each tone's house. This can sometimes wobble as the waveform's shape changes depending on the phase of the tone. So, I allow the pure tone's house to range from a single dwelling to a small apartment complex. In the former case, the walk to it is a single direction. In the latter case, it's a small set of directions (a slight fan, one to each apartment), or a *subspace*.

Since the idea of a subspace captures both possibilities, I'll stop using the word direction and start using the word subspace. Regardless, every encoder passes this step easily. That is, every encoder gives each pure tone a very specific subspace.

![The subspace test: Q1 to Q3](/assets/img/posts/swiss-cheese-fig4.png){: style="width: 80%; display: block; margin: 0 auto;"}

***Figure 4.** The subspace tests, drawn in two dimensions. Q1. The tone alone sets its subspace (shaded blue). Q2. The tone's walk in a mixture (solid blue arrow) splits into two parts: the part that runs along the subspace (thick blue line) and the part that strays off it (dotted line). The tone only partly walks in the original subspace's direction. Q3. The same split for a decoy tone's walk. The decoy walks less along the original subspace's direction than the tone in Q2, but still somewhat. Numbers are illustrative.*

*Q2: does the encoder still walk within that subspace when the tone joins a mixture?* I add each pure tone to 60 different mixtures, where each mixture has three harmonic stacks (each stack contains six pure tones), carefully chosen so that none of their frequencies come too close to that of the pure tone. Then I encode the mixture twice (once with the tone and once without) and subtract the two. The residual is a crude measure of the pure tone's contribution to the mixture token. I.e., it is the path the encoder took from one mixture's house to the next. If it lines up with the pure tone's subspace, we can say that the pure tone keeps the same subspace across contexts. So, I measure the share of the residual that lands within the pure tone's subspace. If that share is 100%, the encoder repeated the tone's walk, and if it is 0%, it took a completely different walk.

*Q3: do other tones share that subspace?* I also repeat step 2 with two decoy tones, and I measure what share of each decoy's residual lands within the original tone's subspace. A good subspace should single out the original tone and keep its neighbors out (to the frequency resolution the encoder allows). I then give each pure tone's subspace a score: the share of the tone's walk that stays within its subspace (Q2), minus the share of the worst decoy's walk that lands within the same subspace (Q3). A score of 1 means the encoder repeats the tone's walk every time, and no other tone shares it. A score of 0 means the walk changes with context, and other tones share the original walk.

The magnitude spectrogram (which is built to expose time-frequency structure) scores 0.98. Each tone basically takes the same walk in every mixture, and other tones generally don't join that walk. The three trained encoders score 0.34 to 0.49, which reflects poor performance in questions 2 and 3.

![Results: how much of each tone's walk stays within its subspace, and how much other tones share it](/assets/img/posts/swiss-cheese-fig5.png){: style="width: 80%; display: block; margin: 0 auto;"}

***Figure 5.** Results pooled over six tone frequencies. Filled blue dots show how much of a tone's walk in mixtures lands within its solo subspace. Open red dots show how much of the worst decoy's walk lands within that same subspace. Score = Filled - open.*

First, pure tones generally don't stay within their original subspace once they join a mixture. On average, only 61–71% of a tone's residual lands within its original subspace, so ~1/3 ends up somewhere else as soon as other notes sound, even though none of them are anywhere near the tone's frequency.

Second, the tone's neighbors share the original subspace. On average, 18–34% of the worst decoy's residual lands within the original tone's subspace. Figure 5 shows the total scores (Q2 - Q3) from three trained models, plus a spectrogram baseline.

In short, trained encoders give each pure tone a clear subspace (Q1), but that tone doesn't walk within that subspace once it has company (Q2), and other tones end up walking there instead (Q3). This ultimately means that the subspace each tone is encoded in depends on what else is in the signal at that time. Therefore, the subspaces are less reusable. Which seems less useful when we want to generalize over tones and compositions of them.

## Conclusion

Post 1 established that the encoder tokenizes whole chunks of the signal at once. The open question was whether or not this tokenization scheme also gives recurrent sub-token time-frequency structure a stable direction.

Recent probe studies suggest that they do. However, these tests generally don't consider mixtures. When we also test mixtures, it seems that the encoders give context-dependent directions, not stable ones. None of this means the probe studies are wrong. They let us confirm that some holistic waveform shape has a reliable subspace. The trouble is that, when the signal is a single pure tone, a high score on this test is easy to conflate with the idea that sub-token structure also has a subspace a downstream model can rely on. This post was meant to tease these two things apart, as the second one is necessary for generalization and fine control.

Post 3 theorizes why this might happen. To that end, I'll leave us on a cliffhanger: the spectrogram baseline scored ~0.98 in the above tests, and the trained encoders scored 0.34 to 0.49. However, if we test randomly initialized versions of the same encoders (to simulate those encoders before training), they score 0.87 to 0.88. In short, randomly initialized encoders give sub-token time-frequency structure a stable subspace, and training seems to take it away. Why?

## References

- Alain, G., & Bengio, Y. (2016). Understanding intermediate layers using linear classifier probes. [arXiv:1610.01644](https://arxiv.org/abs/1610.01644)

- Bricken, T., et al. (2023). Towards monosemanticity: Decomposing language models with dictionary learning. *Transformer Circuits Thread*.

- Cunningham, H., Ewart, A., Riggs, L., Huben, R., & Sharkey, L. (2023). Sparse autoencoders find highly interpretable features in language models. [arXiv:2309.08600](https://arxiv.org/abs/2309.08600)

- Défossez, A., Copet, J., Synnaeve, G., & Adi, Y. (2022). High fidelity neural audio compression (EnCodec). [arXiv:2210.13438](https://arxiv.org/abs/2210.13438)

- Evans, Z., Parker, J. D., Carr, C. J., Zukowski, Z., Taylor, J., & Pons, J. (2024). Stable Audio Open. [arXiv:2407.14358](https://arxiv.org/abs/2407.14358)

- Hewitt, J., & Liang, P. (2019). Designing and interpreting probes with control tasks. *EMNLP-IJCNLP*. [arXiv:1909.03368](https://arxiv.org/abs/1909.03368)

- Kumar, R., Seetharaman, P., Luebs, A., Kumar, I., & Kumar, K. (2023). High-fidelity audio compression with improved RVQGAN (DAC). *NeurIPS*. [arXiv:2306.06546](https://arxiv.org/abs/2306.06546)

- Mikolov, T., Yih, W., & Zweig, G. (2013). Linguistic regularities in continuous space word representations. *NAACL-HLT*, 746–751. [aclanthology.org/N13-1090](https://aclanthology.org/N13-1090)

- Park, K., Choe, Y. J., & Veitch, V. (2024). The linear representation hypothesis and the geometry of large language models. *ICML*. [arXiv:2311.03658](https://arxiv.org/abs/2311.03658)

- Reason, J. (2000). Human error: Models and management. *BMJ*, 320(7237), 768–770.
