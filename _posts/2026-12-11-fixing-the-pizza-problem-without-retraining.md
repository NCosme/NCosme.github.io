---
layout: distill
title: "Part 4: Fixing the pizza problem without retraining"
description: "We can recover the structure that training scrambles, without retraining."
date: 2026-12-11 09:01:00
tags: audio interpretability
categories: structural-bottlenecks
authors:
  - name: Nicole Cosme-Clifford
    url: "https://nicole-cosme-clifford.com"

toc:
  - name: "One idea: rotate to a more friendly basis"
  - name: "The idea: a change of basis in the latent"
  - name: "The fixed basis edges out the learned basis"
  - name: "The fixed basis has meaningful costs"
  - name: "Doesn't this contradict the bitter lesson?"
  - name: "References"
---

*This work is based on my dissertation research, done at Yale. All views are my own.*

Post 3 likened the trained encoders to a pizzeria whose claim to fame is that every slice is a stack of toppings. This means that if you only want mushrooms, you're out of luck. They are buried somewhere slightly different inside each stack, and you have to search to find them.

This post offers one idea for recovering some of the structure we want without incurring a lot of debt to do it. Given a pizza slice with a stack of toppings, I just change how the stack is represented on the slice (a basis refactor). In short, I rearrange the toppings on each slice into rows, where every row has a reliable identity and sits in the same spot on every slice: the mushroom row, the sausage row, and so on. The important piece is that we aren't expending the cost to bake a new pizza. We are only expending the cost to rearrange things in a predictable way.

This is far from the only way to improve capability. But it's cheap, it leaves the encoder and decoder exactly as they are, and it lets us eke more capability out of an already trained model by recovering the kind of structure Posts 2 and 3 found missing. So, it is at least worth exploring as an option.

## The idea: a change of basis in the latent

An encoder is effectively a compression map from the raw waveform to the latent. The main compression agents are convolutional downsampling steps. These are just regular convolution kernels, but we skip values in the output. So a stack of them coarsens the signal in time very quickly. That's useful because each token ends up summarizing a long stretch of audio, which means downstream models have fewer tokens to process. DAC, for example, turns 44,100 samples a second into ~86 tokens (Kumar et al., 2023).

However, it is somewhat less useful in frequency. Downsampling in time often causes frequency components to fold to lower-frequency proxies. The idea is that if we uniformly sample a tone 44100 times per second, we see all the bends and twists in the tone. But if we uniformly sample it, say, 86 times per second (about DAC's token rate), we might miss some of those bends and twists, leading us to think that we're actually sampling a slower frequency. For example, a 440 Hz tone might show up as a 9 Hz proxy. This applies to frequency components within single tones and mixtures.

![Folding: a fast tone sampled too slowly looks like a slow one](/assets/img/posts/pizza-fix-fig1.png){: style="width: 80%; display: block; margin: 0 auto;"}

*Figure 1. Folding. A fast tone (solid) sampled too slowly (dots) looks like a much slower tone (dotted): its proxy. Sounds synthesized for clarity.*

Folding is not much of a problem if the original components and their proxies remain one-to-one. If this happens, then we could reason over or control proxies and this would effectively translate to the original components. But it's a huge problem if the one-to-one mapping gets corrupted. The main way this happens is that two original components fold to the same proxy. Digital signal processing calls this *aliasing* (Oppenheim & Schafer, 2010). Once this happens, any systems downstream of the alias will have a really hard time pulling those components apart.

The collapse rate from aliasing in mixtures turns out to be predictable, given the components in the mixtures and the downsampling schedule of the encoder (I show this in my dissertation). For most real signals, collapse is approximate, as frequency components are localized packets of narrowband energy that repeat in a fuzzy way between signals. The fuzziness makes things approximate. So, for the sake of argument, I'll assume aliasing is a small problem, and most components keep a proxy of their own.

In this case, we just need to find each proxy's frequency. If each proxy stands for one original component, catching the proxy lets us read and change that component indirectly. We can consider this by analogy to a spectrogram. Post 1 described how a spectrogram refactors a record of air pressure over time as a distribution of energy at different frequencies changing over time. These are just two different bases for the same signal. We can do the same thing to each channel of the latent.

Let's run a fixed filterbank along each channel's sequence of tokens, like a spectrogram runs filters along a waveform. Each filter is a short sine wave that fades in and out (a Hann-windowed Gabor atom; Gabor, 1946), and it asks how strongly this channel is oscillating at this frequency right now. Then, let's fit one small linear map per channel that turns the filterbank outputs back into the original latent.

![The fixed basis, built like an autoencoder](/assets/img/posts/pizza-fix-fig2.png){: style="width: 80%; display: block; margin: 0 auto;"}

*Figure 2. The fixed basis, built like an autoencoder. A fixed filterbank turns one latent channel into filter outputs: how strongly that channel is oscillating at each rate over time. This is where we read and edit components. A small linear map then turns the filter outputs back into the channel, nearly exactly, so the frozen decoder gets the input it always did.*

This is SAE-adjacent (Cunningham et al., 2023; Bricken et al., 2023), but the basis is fixed and physics-inspired, rather than learned. Like the SAE, then, the decoder still gets the same input it always did (all three encoders––DAC, Stable Audio Open, and EnCodec––give a cosine similarity of 0.999+). This means that reconstruction accuracy for the whole model stays high. For anyone interested, technical details, including how I chose the filters, are in this paper: [arXiv:2607.08545](https://arxiv.org/abs/2607.08545).

With this said, the similarity to SAEs made me wonder if a learned basis could be better than a fixed basis. After all, there are a number of bases we could reach for here. SAEs are certainly more popular, but they have their issues (e.g., Chanin et al., 2025; Kantamneni et al., 2025). And fixed things risk throwing us back into the bitter lesson (Sutton, 2019). So, how do the two stack up?

## The fixed basis edges out the learned basis

I tested the fixed basis head-to-head against various SAEs on DAC, using the same dataset and the same kind of control task: can we change one frequency component within a mixture, without changing the rest of the mixture (e.g., pitch shift)? I ended up with pages upon pages of results. But I've distilled the flagship ones here:

**The fixed basis gives more reliable directions than the learned one.** If I make the same change to a tone in 200 different mixtures, does the latent space encode that change the same way each time (similar to the tests in Posts 2 and 3)? I measured this on a scale from 0-1, where 1 means the representation registers the change in an identical way every time. The raw latent scores 0.47 (consistent with the stats in Post 2), the SAEs score 0.49–0.62, and the fixed basis scores 0.94.

**The fixed basis gives more specific directions** **than the learned one.** Do different kinds of changes stay distinct from each other? Is it possible that the fixed basis just encodes everything the same way, or is each stable encoding truly unique? The raw latent scores 0.28, suggesting that many tones share a direction (again, consistent with Posts 2 and 3). The SAEs score 0.52, which is better but not great. The fixed basis scores 0.93, which combined with the results from the first test, suggests that the fixed basis gives single components stable, unique directions.

**The fixed basis gives more compact directions** **than the learned one.** The average SAE spreads one pure tone across ~17 of its features. However, the fixed basis spreads across ~2 (it should be only 1, but there is some inevitable spectral leakage into neighboring bins). When I dug in further and tested with mixtures, the SAEs did pick up some frequency-specific features in a small number of bins, but they were among the weakest features. The top features tracked texture, as Post 3 would predict.

**The fixed basis permits clear edits, but the learned basis does not.** To actually change one component in a mixture to another, we have to do two things. First, we have to clear the old component's direction, and then we have to add the new component's direction. We should acknowledge right here and now that this is a fuzzy science, given that components are localized packets of energy that have gone through folding and reshaping during their travels to the encoder. But to the extent that any kind of change here is worthwhile or possible, adding actually turns out to be much easier than erasing. 

Let's consider addition. Since the fixed basis and the learned one both encode pure tones in a reliable way (established in Post 2), we can just add a pure tone's direction to a mixture's token, and we can mostly get away with it. This works even in the raw latent: we can move along a tone's solo walking direction starting from the mixture's house, and the decoder mostly plays along. I have two thoughts about this. On one hand, this isn't a real edit in the sense that we're moving in a tried-and-true context-independent direction. We're moving in one possible direction, and it works some of the time. On the other hand, if it works at least some of the time, that counts for something. In sum, this is somewhat of a shoddy edit, but it does work. However, this approach does not work to remove a component.

Removing a tone means retracing the walk the encoder actually took when that tone joined this mixture. As Post 2 showed, that walk changes from mixture to mixture in the trained latents, and the mixture alone doesn't tell us which one it was. We could work it out if we also had the mixture without the tone: encode both and subtract. But that's just interpolating between two endpoints we already know, and it only works for that one pair of sounds, so nothing downstream can learn it once and reuse it (bad for downstream generalization, which is the actual focus of this series). 

To prove this, we can try to do a one-ended interpolation, where we start with a mixture and subtract the direction of a pure tone. When we do this, then decode the token at the landing point and compare it to the real target mixture, it does not work. In the raw latent space, for example, this move only lowers the old note by 9 dB, so it's still very clearly audible. The SAE bases perform about the same. However, in the fixed basis, the old note drops to the noise floor, which means it is effectively gone. And this makes sense. In the fixed basis, a tone takes the same walk in every mixture, so the directions we learn from the pure tone work both ways: they add the tone and remove it.

![Adding vs removing a tone, as walks](/assets/img/posts/pizza-fix-fig3.png){: style="width: 80%; display: block; margin: 0 auto;"}

*Figure 3. Adding vs removing a tone, drawn as walks on the map from Post 2. Left: adding 440 Hz's solo walk to a mixture works in any basis, because the decoder plays along. Middle: in the raw latent, the walk the encoder actually took when 440 Hz joined the mixture (purple) isn't the solo walk (orange), so subtracting the solo walk misses the mixture without the tone. Right: in the fixed basis, the two walks are the same, so subtracting lands. Positions are illustrative.*

This last point gives us something really useful to say: reading or removing specific components in a mixture needs those components to have fixed, unique directions or subspaces. This does not work at all in the raw latents. And this is precisely because in the raw latents, there is no one place to erase, because one tone does not walk in one subspace. It travels through many. And the SAEs don't seem to solve this entanglement. 

In this sense, the fixed basis actually edges out all the learned bases I tested. This does not mean the fixed basis is always better. Some other learned basis may outcompete it, and there is plenty of room to do so. But for the tasks outlined here, and where we know the structure we want, it seems to be cheaper and more precise than the learned bases I tested at this point in time. However, it also has costs.

## The fixed basis has meaningful costs

The biggest cost is the good old time-frequency tradeoff (Gabor, 1946). In order for the filters in the fixed basis to lock onto slow rates, they have to observe a decent chunk of the latent token stream. Each refactored frame, as written, reflects ~1.5x the time span of the encoder's original tokens. I did test a matched-length version, which also worked, but it was fuzzier in frequency because the time windows were shorter. This is all to say that choosing a filter length requires us to choose an acceptable point on the time-frequency tradeoff curve, and to accept that there may be no such point. Every point sacrifices something.

Second, I assume here that nothing aliases, which is naive. Of course things will alias, and some original components will share a latent proxy. This means that operations on that proxy will affect both components. As the signal becomes denser, this risk increases. I do think it can be mitigated by a smart choice of stride schedule IF you know, or can reasonably approximate, the structure of the data in advance (but of course, this only applies to new training runs).

Third, this is not the best way to analyze audio. If all you want is to analyze a recording, a spectrogram of the raw audio input is finer in resolution and doesn't fold. The added value here is that the fixed basis gives time-frequency structure a stable, unique direction inside the model, such that moving along this direction effects meaningful change to the latents (and the decoded output). This just means that edits can sit inside the model in an age where that kind of thing increasingly matters, extending the things we can do with a trained model without the expense of retraining.

Fourth, in a generative model, any edits we can make ultimately depend on what the decoder has already seen. Say we have a model that quantizes its latents to a codebook (e.g., Zeghidour et al., 2022; Kumar et al., 2023). The edit above is essentially an open-ended interpolation. Unlike traditional interpolation, we don't need to know the endpoint to make a move; we can just specify the direction we want to go. If we make a change that produces an entirely novel latent, it will be quantized to the nearest codes and decoded. However, the nearest codes might erase the intended change because the model has never seen anything like that latent. I hit this problem a few times, and it caused some cool and trippy artifacts in the decoded audio (random voices, random notes, random sounds, etc.). For anyone who wants to make fun sound art that could play in a Williamsburg coffee shop, try this. 

Fifth, a fixed filterbank beating a learned SAE sounds like it runs against the bitter lesson (Sutton, 2019), the idea that learned methods tend to beat hand-built ones once they scale. And that feels like setting myself up for failure. But I think this is somewhat true and somewhat untrue. On the one hand, a fixed basis is deliberately rigid, which leaves it inflexible to the challenges that come with representing concentrations of energy in continuous space. There is room to improve. Perhaps some other learned basis can expose the same recurring structure while being flexible about the nature of that structure. On the other hand, acoustic physics specifies recurring structure clearly enough that I genuinely believe neural nets should find it, regardless of the basis (this is not true of language). My current thinking is to fix just enough to make up for what the encoder might obscure, and let learning reason over that structure, just as auditory perception seems to do. This could look like a fixed basis or training pressure that just narrows the search space. 

To that point, the proposed basis is one highly experimental idea for an already trained model. Other ideas: design the encoder's downsampling so fewer frequencies fold together, put a fixed filterbank in front of the encoder instead of behind it (e.g., Ravanelli & Bengio, 2018; Zeghidour et al., 2021), or train a small learned adapter on mixtures rather than on solo tones. But for now, the thing I like about the fixed basis is that it doesn't ask anything extra of the encoder. It's just a cheap capability gain.

That idea travels beyond audio. Any frozen encoder that operates in domains for which spectrotemporal structure has meaning (e.g., sensory encoders in robotics, neural signal decoding algorithms in BCI) has an analogous challenge. So a fixed reader matched to the local frame rate may also help recover structure here without touching the model. Post 5, the last in the series, explores this idea.

*Claude helped edit grammar and make figures for this post.*

## References

- Bricken, T., Templeton, A., Batson, J., Chen, B., Jermyn, A., Conerly, T., et al. (2023). Towards monosemanticity: Decomposing language models with dictionary learning. *Transformer Circuits Thread*. [transformer-circuits.pub](https://transformer-circuits.pub/2023/monosemantic-features/index.html)

- Chanin, D., Wilken-Smith, J., Dulka, T., Bhatnagar, H., Golechha, S., & Bloom, J. (2025). A is for absorption: Studying feature splitting and absorption in sparse autoencoders. *NeurIPS*. [arXiv:2409.14507](https://arxiv.org/abs/2409.14507)

- Cosme-Clifford, N. (2026). Structural bottlenecks on frequency representation in end-to-end audio models. [arXiv:2607.08545](https://arxiv.org/abs/2607.08545)

- Cunningham, H., Ewart, A., Riggs, L., Huben, R., & Sharkey, L. (2023). Sparse autoencoders find highly interpretable features in language models. [arXiv:2309.08600](https://arxiv.org/abs/2309.08600)

- Gabor, D. (1946). Theory of communication. *Journal of the Institution of Electrical Engineers, Part III*, 93(26), 429–457.

- Harris, F. J. (1978). On the use of windows for harmonic analysis with the discrete Fourier transform. *Proceedings of the IEEE*, 66(1), 51–83.

- Kantamneni, S., Engels, J., Rajamanoharan, S., Tegmark, M., & Nanda, N. (2025). Are sparse autoencoders useful? A case study in sparse probing. *ICML*. [arXiv:2502.16681](https://arxiv.org/abs/2502.16681)

- Kumar, R., Seetharaman, P., Luebs, A., Kumar, I., & Kumar, K. (2023). High-fidelity audio compression with improved RVQGAN (DAC). *NeurIPS*. [arXiv:2306.06546](https://arxiv.org/abs/2306.06546)

- Oppenheim, A. V., & Schafer, R. W. (2010). *Discrete-Time Signal Processing* (3rd ed.). Pearson.

- Ravanelli, M., & Bengio, Y. (2018). Speaker recognition from raw waveform with SincNet. *IEEE SLT*. [arXiv:1808.00158](https://arxiv.org/abs/1808.00158)

- Sutton, R. (2019). The bitter lesson. *Incomplete Ideas*. [incompleteideas.net](http://www.incompleteideas.net/IncIdeas/BitterLesson.html)

- Zeghidour, N., Teboul, O., de Chaumont Quitry, F., & Tagliasacchi, M. (2021). LEAF: A learnable frontend for audio classification. *ICLR*. [arXiv:2101.08596](https://arxiv.org/abs/2101.08596)

- Zeghidour, N., Luebs, A., Omran, A., Skoglund, J., & Tagliasacchi, M. (2022). SoundStream: An end-to-end neural audio codec. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 30, 495–507. [arXiv:2107.03312](https://arxiv.org/abs/2107.03312)
