---
layout: distill
title: "Part 3: Latent audio spaces have a...pizza problem?"
description: "Randomly initialized audio encoders give components consistent directions because they behave almost linearly; training makes the signals reaching their activations much larger, which pushes them into the nonlinear regime, and the directions become context-dependent."
date: 2026-12-11 09:02:00
tags: audio interpretability
categories: structural-bottlenecks
authors:
  - name: Nicole Cosme-Clifford
    url: "https://nicole-cosme-clifford.com"
    affiliations:
      name: Yale University
toc:
  - name: "Randomly initialized encoders behave near-linearly"
  - name: "Trained encoders behave non-linearly"
  - name: "Learned weights push trained models into highly nonlinear regimes"
  - name: "EnCodec is (kind of) an exception"
  - name: "But, wait...isn't this what activation functions are supposed to do?"
  - name: "The trained latent space is texture-based"
  - name: "References"
---

*This work is based on my dissertation research, done at Yale. All views are my own.*

Every post so far has spotlighted some AI problem named after delicious food. Post 1 talked about strawberries. Post 2 talked about swiss cheese. This post is bringing it back home to Brooklyn. We're talking about pizza.

In a 2023 paper, Zhong et al. showed that neural networks trained on the same task, and to the same degree of accuracy, can learn completely different internal algorithms for doing modular arithmetic. For example, some networks learned modular addition by trig identities (they likened this to a clock face) and others learned it by taking averages (dividing the circle like a pizza).

Likewise, audio encoders paired with decoders and trained to reconstruct sound can learn many different representations. That is, there are many valid representations a model can use to achieve high reconstruction fidelity. Nothing requires the kind of physically recurrent structure introduced in Post 1 to have a stable, context-independent representational direction. In fact, Post 2 argued it largely does not. Why?

We can borrow and broaden the pizza analogy (why not?). Let's imagine two dueling pizzerias on opposite street corners. The first pizzeria puts only one kind of topping on each slice (pepperoni, chicken cutlet, sausage, mushrooms, not pineapple, etc.). It then lays out all the slices by topping. If you only like mushrooms, you know exactly where to find them. All instances of mushrooms live in one general place and no other places. And if you want mushrooms and pepperoni, you take one of each and make a weird but delicious sandwich. The discussion below will show that this is roughly what randomly initialized encoders give us.

The second pizzeria piles a single stack of toppings onto every slice, and lays out its counter by a holistic summary of each stack (e.g., spicy, meaty, spicy and meaty). There are plenty of mushrooms to be found, but no mushroom slice and no mushroom label. Instead, every mushroom is buried in a stack of pepperoni, sausage, chicken cutlet, and not pineapple. To isolate one, you have to grab a whole stack and pick it out. And what you learn picking one mushroom out of one stack doesn't help much with the next, because they're in a different place each time. This is roughly what the trained encoders give us (with more pineapple).

![Two pizzerias: one topping per slice vs. mixed stacks on every slice](/assets/img/posts/pizza-pizzerias.png){: style="width: 65%; display: block; margin: 0 auto;"}

This all seems counterintuitive, given how many people have advocated for representations to explicitly encode time-frequency information in a context-independent way (a small smattering: Ravanelli & Bengio, 2018; Engel et al., 2020; Zeghidour et al., 2021). Why does training seem to subvert an otherwise time-frequency organized representation?

I'm still digging into this, but I think at least part of the picture comes down to linearity.

## Randomly initialized encoders behave near-linearly

We might recall from Post 1 that audio analysis often involves translating between time and frequency. For example, a microphone gives us a 1D record of air pressure over time, and a short-time Fourier decomposition approximates that record as a time-varying *linear* sum of frequency components. This is useful because time-frequency structure is recurrent structure in acoustics (see Post 1). If an audio encoder wants to learn this structure, it has to do some version of this translation too. Specifically, it needs to preserve time-frequency structure in the latents produced by the last layer (I called these *audio tokens* in Posts 1 and 2), so it can be reasoned over by downstream models.

The encoder's main tool for doing this is the 1D convolutional filter. These filters are basically time-domain shape templates. In the encoder's first layer, for example, a filter slides along the raw waveform and responds to chunks of that waveform according to how well they match. Deeper filters no longer see the raw waveform directly. Each one reads the outputs of the layer before it, so it effectively (and indirectly) sees a wider stretch of the waveform.

Let's pretend for a minute that an encoder is nothing but stacked convolutions. Then the whole stack effectively behaves as one long filter over the raw signal, because filtering a filtered signal is still just filtering. In other words, this stack is one big linear map. This has been well theorized in DSP literature (e.g., Oppenheim & Schafer, 2010), and this literature also implies a convenient property: a linear stack's response to a mixture should be roughly the sum of the responses to its parts (linear superposition). This ultimately means that a part will land in the same place whether it occurs alone or in some mixture. If the part is a recurrent time-frequency structure, this feels like the kind of direction we are after.

However, real encoders aren't pure convolutional stacks. Between the conv layers sit other operations, like activation functions and normalization, which can (and should, by conventional ML wisdom) bend the signal. If this happens, the stacks become nonlinear. Does this happen in practice?

It depends on training.

I tested three encoders: DAC, Stable Audio Open, and EnCodec (Kumar et al., 2023; Evans et al., 2024; Défossez et al., 2022). Randomly initialized versions (PyTorch default init) of DAC and Stable Audio Open are near-linear, meaning they behave close to a pure linear conv stack. (EnCodec is an exception, which I'll discuss later.) To deduce this, I ran a suite of linearity checks. I've included two simple ones here, as a quick example.

First, if we turn the input's amplitude up, the amplitude of the response should grow by the same factor (e.g., if the input's amplitude is twice as big, the output's amplitude should also be twice as big). In the untrained encoders, this is roughly true. Doubling a sound's amplitude makes the response about 2.04–2.07x bigger in amplitude (linear would be 2x).

Second, if we play two sounds together, the response to the mixture should equal the response to the first sound alone plus the response to the second sound alone. To check, I encode each of two pure tones by itself, and add these responses. I then encode a mixture of both pure tones, and I measure how far the response to the sum is from the sum of responses to the pair. The delta is about 15–18% of the pair's response, which is not perfect, but it is close enough to be consistent with the amplitude result. In fact, all linearity tests I ran painted the same picture: the random init encoders behave *near*-linearly for most real sounds in speech, environmental audio, and music.

![Two linearity checks, drawn as walks](/assets/img/posts/pizza-fig1.png){: style="width: 80%; display: block; margin: 0 auto;"}

*Figure 1. Two linearity checks, drawn as walks on the map from Post 2. Left: if the encoder is linear, playing a sound 2× louder should double the walk to its house. Right: walking to tone A and then to tone B should land at the mixture's house. In both, the open circle is where a linear encoder lands, and the square is where an encoder that bends the signal lands instead. The orange line is the miss. Positions are illustrative.*

In Post 2, I scored the direction for a single frequency component across mixture contexts according to consistency (on a scale of 0-1, where 1 means fully consistent). The untrained DAC and SAO scored 0.87-0.88, meaning single components often land in the same place in high-dimensional latent space, though sometimes not, regardless of whether they sound alone or in mixtures. This is consistent with the near-linear picture painted above; not perfect, but close.

## Trained encoders behave non-linearly

The trained encoders are a different story. Doubling the input barely changes the trained encoder's response. What's more, the response to two tones played together is mostly not the sum of the responses to each tone alone. And the direction consistency score tanks, as shown in Post 2.

| Check                                         | Untrained  | Trained        | A perfectly linear encoder |
|-----------------------------------------------|------------|----------------|----------------------------|
| Doubling the input makes the response grow by | 2.04–2.07× | about 1.0–1.1× | 2×                         |
| Mixture gap (0 is best)                       | 15–18%     | 62–66%         | 0%                         |
| Direction consistency score (1 is best)       | 0.87-0.88  | 0.34-0.49      | 1                          |

This all costs time-frequency structure the stable direction it roughly had in the untrained encoders. As training proceeds, the encoder's response to any single component or mixture of them increasingly depends on what else is sounding. Post 2 called these *context-dependent directions*. Rather than giving pieces of time-frequency structure their own directions, the trained encoders represent the full spectrum in a given waveform chunk. Therefore, similar holistic mixtures of components may sit near each other, but similar time-frequency pieces of those mixtures will likely not share a direction.

So, why do the random init encoders act almost linearly, even though every layer has a nonlinear activation function whose job is to bend the signal? Like all phenomena, this likely has multiple causes. But one reason might be that the signals reaching those activation functions are too small to get bent much.

## Learned weights push trained models into highly nonlinear regimes

DAC and Stable Audio Open both use an activation function called Snake (Ziyin et al., 2020; brought to audio by Lee et al., 2023) (x + sin²(αx)/α, where α is a learned parameter for each channel). Snake takes each incoming value (x) and adds a small periodic wave on top of it (sin²(αx)/α). How much that wave adds depends on how big the incoming value is. When the value is tiny, the added wave is very small and the second term in the function is nearly 0. So long as this happens, the output of the function comes out almost exactly as it went in. When the value is larger, the added wave becomes a significant part of the output, and the signal bends.

In the untrained DAC encoder, for the datasets I tested (e.g., FMA, Defferrard et al., 2017; NSynth for music, Engel et al., 2017; LibriSpeech for speech, Panayotov et al., 2015; ESC-50 for environmental sound, Piczak, 2015), the average value arriving at a Snake is about 0.024. At that size, the bending makes up only about 9% of the activation's output. The other 91% is the input passed straight through. In untrained Stable Audio Open the bent part is a bit larger (~19%), but still small. Since nearly every activation passes its input along relatively unchanged, the nonlinear bits don't really bend the signal much, and the whole encoder behaves almost like a pure stack of convolutions. (DAC and Stable Audio Open also use normalization, but they normalize their weights (Salimans & Kingma, 2016), so that step doesn't bend the sound.)

One caveat might be that this near-linear behavior isn't built into the architecture. It depends on the signals staying small, and that depends on both the weights and how loud the input is. The default random weights happen to keep things small. Bigger starting weights, or a loud enough input, would push the untrained encoder into the range where Snake bends. When I turned the input level up and down, the same random init encoders started to bend in the top 10 dB (near the loudest levels a digital audio file can have). Regardless, the point in mentioning this is that there exists some weight configuration in both architectures, such that the encoder behaves near-linearly.

The trained encoders seem to move away from this kind of configuration. Looking inside the trained DAC encoder, the values arriving at the Snakes are much bigger (typically ~0.22 instead of 0.024, roughly 9x larger). At that size, Snake's added wave is no longer small. It now makes up about half of each activation's output, up from 9%. This phenomenon is similar in Stable Audio Open. Why?

Training changes the weights in the convolutions, as well as each Snake's own parameter (α), which controls how sharply it bends. To see if both matter equally, I swapped them. I took the trained DAC encoder and reset every Snake setting to its random init value. Then I took the untrained encoder and gave it the learned Snake settings.

The trained encoder without modifications grows 1.11x when its input doubles, and its gap between a mixture and the sum of its parts is 72%. With its Snake settings reset to the untrained values, it grows 1.12x and its gap is still 72%, so resetting the nonlinearity doesn't change much. The untrained encoder grows 2.11 times with a 22% gap. Given the trained Snake settings, it grows 2.08 times with an 18% gap, still close to linear. This suggests that the weights are overwhelmingly important to the degradation of linearity, but the nonlinearity's learned parameter less so. (It's worth noting that α barely moved during training: the typical α went from 1.0 to about 0.8).

|                       | Untrained Snake α | Trained Snake α |
|-----------------------|-------------------|-----------------|
| **Untrained weights** | 2.11×, 22% gap    | 2.08×, 18% gap  |
| **Trained weights**   | 1.12×, 72% gap    | 1.11×, 72% gap  |

*Table 1. Swapping the learned parts. Each cell shows how much the response grows when the input doubles (2× is linear) and the mixture gap (0% is linear). Changing the weights (rows) moves the numbers. Changing Snake's α (columns) barely does.*

## EnCodec is (kind of) an exception

EnCodec is the odd one out in all oof this, though it still supports the argument here. Unlike DAC and Stable Audio Open, its randomly initialized copy already fails both checks. Doubling the input makes its response grow only about 1.1x, not 2x, and its mixture gap is 88%, worse than the above two trained encoders. It also has no stable directions for time-frequency structure.

So before it has seen any data, EnCodec already behaves like a trained encoder in the respects measured here. A good part of the difference comes down to one architectural choice. After every convolution, EnCodec rescales its signal so that it comes out at the same overall size no matter how loud the input was (a step called time group normalization; Défossez et al., 2022). And because the step keeps the signal at a fixed, fairly large size, EnCodec's activation function (ELU; Clevert et al., 2016) gets values big enough to bend. When I take that step out of the untrained EnCodec, it behaves like the untrained DAC and Stable Audio Open. Doubling the input grows the response about 1.8 times, the mixture gap drops from 88% to 22%, and 94% of tones get a stable direction. Woo hoo!

(EnCodec also has an LSTM near the end of its encoder. I haven't tested how it affects directions, so I treat EnCodec's numbers as a special case.)

## But, wait...isn't this what activation functions are supposed to do?

Honestly, none of this should be surprising. Bending is what activation functions are for. Without them, as we saw in Section 2, any stack of convolutions collapses into one big filter. In fact, the classic argument for nonlinearity is that it lets a network pull out structure that no linear cut can separate (Cover, 1965; Minsky & Papert, 1969). We still need that here.

Technically, an encoder's job is compression. It has to fit a waveform into a fixed budget of numbers (an audio token) while keeping whatever the decoder needs to rebuild the sound. But compressing well requires sorting. The encoder has to keep apart the sounds the decoder must rebuild differently, and it can let go of differences that don't change what comes out. So it needs nonlinearities to draw lines a linear map can't.

The problem is that many kinds of classes can work for this objective. As it is practiced, nobody hands the encoder a menu that says to sort by things that physics or human perception prefers. This only happens if we build it into the architecture or the training, or if sorting by these things happens to be the cheapest way to reconstruct sound.

So I read the shift from a near-linear to a nonlinear regime partly as a side effect of natural training dynamics. Training adjusts the weights in whatever direction lowers the loss, and for these models, with these budgets, that direction leads out of the near-linear zone. As we might expect it to. With that said, if the trained encoder isn't sorting sounds by internal time-frequency structure, what is it sorting them by?

## The trained latent space is texture-based

Mostly, by *texture*: the overall statistical character of a sound, like how bright, noisy or rough it is (McDermott & Simoncelli, 2011).

First, we can look at which sounds end up as neighbors. In the untrained encoders, neighbors are mostly windows whose waveforms look alike at that instant. Of a token's ten nearest neighbors in the latent, about half are also among its ten nearest neighbors in the raw waveform (chance would be 0.3%). Those neighbors generally come from completely different sounds that just happen to have a similar shape in that window. After training, the overlap drops to 12–17%. So, the trained encoders still notice waveform shape, but much less.

Second, we can look at what makes a token move in the latent space. If we encode a pure tone as a series of tokens via the untrained encoders, 84–93% of token variation comes from where in the tone's cycle each frame lands. This is also true for mixtures, but the variation depends on the sum of all frequency components at specific phases at specific times. In the trained encoders, that share falls to 48–64%. The difference is that the trained encoders shift toward organizing the space by phase-invariant holistic frequency content (the sum of all frequency components at any phase). This is closer to what we might see in a magnitude spectrogram. In other words, trained tokens from the same kind of sound (same total frequency distribution) stay closer together, although as noted in earlier posts, similar pieces of these sounds do not group.

Third, we can ask what those regions in the trained space correspond to. Textural properties of the whole sound, like loudness, brightness and noisiness, predict most of the variation among tokens. And properties like brightness get stable directions when I test them. Perceptual features like pitch and chords, which live in the relationships between specific frequency components, don't.

So training changes how the latent space is organized, shifting away from phase-varying waveform shapes to phase-invariant holistic spectral character. That's a sensible choice for reconstruction and generation, where getting the overall character is important. But it, unfortunately, sacrifices stable directions for sub-signal time-frequency structure.

We can sum this up by thinking of a map projection. The Earth is 3D. Any flat map of the Earth has to distort something, because you can't flatten the surface of a globe onto paper without stretching it. This is why Greenland is often the size of Africa. If we try to measure 10 miles on the map in Greenland and 10 miles in Namibia, those two measurements correspond to very different actual measurements on Earth. So our measurement device doesn't translate across the map. We need unique devices for each region.

Likewise, a trained encoder is a nonlinear map from sound to tokens, and it also distorts distances. Up close, within one texture neighborhood, it behaves almost linearly. But its local scale and orientation change from one neighborhood to the next. We saw this above with directions: A440's direction depends on the mixture (neighborhood) it's part of. No stable, context-independent direction. But the distortion issue also affects motion through the latent space. For example, changing A440 to another note moves the token one way in a bright, noisy sound, and a different way, by a different amount, in a dark, tonal sound. In a linear map, neither would happen. A tone would land in the same place, and the same change would move the token the same way, regardless of context.

![The same change on an even grid and a warped grid](/assets/img/posts/pizza-fig2.png){: style="width: 65%; display: block; margin: 0 auto;"}

*Figure 2. The same change, two different walks. Left: on an even grid (a linear map), changing A440 to another note is the same walk no matter which mixture we start from. Right: the trained encoder warps the grid, so the same change becomes a walk of a different length and direction in each mixture. Schematic, not data.*

For a downstream model, this could be costly. A model reading tokens from a trained encoder can't learn what A440 looks like once and reuse it everywhere. It has to learn A440 again in each neighborhood. Returning to our opening pizzeria analogy, a customer who only wants mushrooms can't just ask for the mushroom slice. They have to find every slice that has mushrooms in it, and learn where the mushrooms are in each one.

I think the big takeaway is this: the second pizzeria plays by its own fun Brooklyn rules, and if we want to eat pizza there, we need to know the rules first. Likewise, the trained encoders organize their latent spaces around phase-invariant textural chunks but sacrifices recurring time-frequency structure within those chunks. And we need to know this if we want to use them for tasks that depend on that sub-structure.

This lands fairly close to some recent work in the LLM interpretability space, which argues that individual neurons are actually legible, but they encode the model's own way of carving things up, not ours (Cammarata, 2026). In a way, this is all kinda obvious. Left to its own devices, the encoder learns its own way of organizing sound, which is exactly what we asked it to do.

**Bonus: Won't scale fix this?** A natural objection is that more data, compute or parameters will sort it out. I am skeptical of this. Scaling laws (e.g., Kaplan et al., 2020) generally track the training objective (how well the sound is rebuilt, how plausible the output is), and as this post argued, an encoder can do very well on that objective without giving each part a stable direction. More data of the same kind gives the encoder a finer view of the same texture-based manifold, so I'd expect the same kind of organization, just more of it. More compute without a new architecture mostly means training the same encoder longer, toward the same objective, which doesn't seem like it will solve the texture problem either. More parameters could help, in theory, but nothing in a typical reconstruction loss (even a spectral loss) rewards spending them on stable directions. Getting stable directions out of training would take a new pressure in the objective, something that rewards them directly. Or...refactoring the existing basis. This is the topic of Post 4.

## References

- Allen, J. B., & Rabiner, L. R. (1977). A unified approach to short-time Fourier analysis and synthesis. *Proceedings of the IEEE*, 65(11), 1558–1564.

- Cammarata, N. (2026). Neural networks are already clean. Goodfire. [already-clean.goodfire.com](https://already-clean.goodfire.com/)

- Clevert, D.-A., Unterthiner, T., & Hochreiter, S. (2016). Fast and accurate deep network learning by exponential linear units (ELUs). *ICLR*. [arXiv:1511.07289](https://arxiv.org/abs/1511.07289)

- Cover, T. M. (1965). Geometrical and statistical properties of systems of linear inequalities with applications in pattern recognition. *IEEE Transactions on Electronic Computers*, EC-14(3), 326–334.

- Defferrard, M., Benzi, K., Vandergheynst, P., & Bresson, X. (2017). FMA: A dataset for music analysis. *ISMIR*. [arXiv:1612.01840](https://arxiv.org/abs/1612.01840)

- Défossez, A., Copet, J., Synnaeve, G., & Adi, Y. (2022). High fidelity neural audio compression (EnCodec). [arXiv:2210.13438](https://arxiv.org/abs/2210.13438)

- Engel, J., Resnick, C., Roberts, A., Dieleman, S., Eck, D., Simonyan, K., & Norouzi, M. (2017). Neural audio synthesis of musical notes with WaveNet autoencoders (NSynth). *ICML*. [arXiv:1704.01279](https://arxiv.org/abs/1704.01279)

- Engel, J., Hantrakul, L., Gu, C., & Roberts, A. (2020). DDSP: Differentiable digital signal processing. *ICLR*. [arXiv:2001.04643](https://arxiv.org/abs/2001.04643)

- Evans, Z., Parker, J. D., Carr, C. J., Zukowski, Z., Taylor, J., & Pons, J. (2024). Stable Audio Open. [arXiv:2407.14358](https://arxiv.org/abs/2407.14358)

- Kaplan, J., et al. (2020). Scaling laws for neural language models. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361)

- Kumar, R., Seetharaman, P., Luebs, A., Kumar, I., & Kumar, K. (2023). High-fidelity audio compression with improved RVQGAN (DAC). *NeurIPS*. [arXiv:2306.06546](https://arxiv.org/abs/2306.06546)

- Lee, S., Ping, W., Ginsburg, B., Catanzaro, B., & Yoon, S. (2023). BigVGAN: A universal neural vocoder with large-scale training. *ICLR*. [arXiv:2206.04658](https://arxiv.org/abs/2206.04658)

- McDermott, J. H., & Simoncelli, E. P. (2011). Sound texture perception via statistics of the auditory periphery. *Neuron*, 71(5), 926–940.

- Minsky, M., & Papert, S. (1969). *Perceptrons: An Introduction to Computational Geometry.* MIT Press.

- Oppenheim, A. V., & Schafer, R. W. (2010). *Discrete-Time Signal Processing* (3rd ed.). Pearson.

- Panayotov, V., Chen, G., Povey, D., & Khudanpur, S. (2015). LibriSpeech: An ASR corpus based on public domain audio books. *ICASSP*, 5206–5210.

- Piczak, K. J. (2015). ESC: Dataset for environmental sound classification. *Proceedings of the 23rd ACM International Conference on Multimedia*, 1015–1018.

- Ravanelli, M., & Bengio, Y. (2018). Speaker recognition from raw waveform with SincNet. *IEEE SLT*. [arXiv:1808.00158](https://arxiv.org/abs/1808.00158)

- Salimans, T., & Kingma, D. P. (2016). Weight normalization: A simple reparameterization to accelerate training of deep neural networks. *NeurIPS*. [arXiv:1602.07868](https://arxiv.org/abs/1602.07868)

- Zeghidour, N., Teboul, O., de Chaumont Quitry, F., & Tagliasacchi, M. (2021). LEAF: A learnable frontend for audio classification. *ICLR*. [arXiv:2101.08596](https://arxiv.org/abs/2101.08596)

- Zhong, Z., Liu, Z., Tegmark, M., & Andreas, J. (2023). The clock and the pizza: Two stories in mechanistic explanation of neural networks. *NeurIPS*. [arXiv:2306.17844](https://arxiv.org/abs/2306.17844)

- Ziyin, L., Hartwig, T., & Ueda, M. (2020). Neural networks fail to learn periodic functions and how to fix it. *NeurIPS*. [arXiv:2006.08195](https://arxiv.org/abs/2006.08195)
