---
layout: distill
title: "Part 5: Sub-signal control is a watermelon-flavored robotics problem"
description: "Robots perceive through signals (contact, vibration, tactile, motor current, audio) whose recurring parts sit below the token of any learned encoder, so the diagnosis and fix from audio are a research agenda for embodied systems, and a precondition for policies that generalize across contexts."
date: 2026-12-11 09:00:00
tags: audio interpretability
categories: structural-bottlenecks
authors:
  - name: Nicole Cosme-Clifford
    url: "https://nicole-cosme-clifford.com"
    affiliations:
      name: Yale University
toc:
  - name: "How are representational budgets spent?"
  - name: "Questions worth asking of any sensory encoder"
  - name: "References"
---

*This work is based on my dissertation research, done at Yale. All views are my own.*

It was hot in Brooklyn this summer, so I shared some cold watermelon with my one-year-old. He normally eats fruit with his hands, but once he saw me use a fork, he wanted one too. After a few missed attempts (baby forks are dull and bendy), he speared a piece and ate it. I was thrilled, and reminded of Moravec's paradox (Moravec, 1988).

Learning to use a new utensil is a complex neuromechanical action, but my little one was likely not figuring it out from scratch. My weekly baby emails tell me he was reusing sensorimotor memory from past interactions with objects. That's interesting from a representation learning standpoint, because reusing sensorimotor memory requires the body to encode sensory input in a way that lets similar experiences be meaningfully related. (Just like the auditory system does with sound; see Posts 1-3).

Take slip correction. As I understand it, friction between a slipping fork and the hand produces a vibration with characteristic frequency structure. The hand makes that input both legible and usable, just like the cochlea does: sensory nerve fibers turn the vibration into an electrical response the nervous system can read, and the mechanoreceptive endings on those fibers sort that response into broad, frequency-tuned channels. This gives the body terms it can use to compare a new event to past ones. If a silicone spoon and a fork have similar contact physics, they should excite the same channels in similar ways, so the two events can relate through their shared terms. Without this kind of piece-wise encoding, reuse gets harder whenever some of the terms match but the overall context differs.

Less watermelon for the baby.

This is a gloss of a complex and specific process, but it makes a general point that echoes the argument I've been making for audio throughout this series. Encoding is one part of a larger system, and it sets the vocabulary that the rest of the system gets to work with. That holds for anything that encodes data, but it's pressing for the learned encoders in physical AI systems. We increasingly want to interact directly with the representations these encoders learn, to improve performance, debug, and keep systems safe. Do those representations support meaningful interaction, the way human touch seems to?

Maybe. This series has been asking that question in audio, where the physics is well understood and learned encoders are the industry standard. But I'm increasingly interested in tactile encoding as well. So, this last post is super speculative and question-forward. It asks what the things I discussed in previous posts mean for tactile sensing robots.

Fair warning: (1) tactile sensing has other kinds of structure (e.g., pressure, shape) that I haven't studied, so I won't claim anything about those here. (2) I'm still quite new to this domain, so I'm definitely wrong about some of this, but I will refine as I learn!

## How are representational budgets spent?

When we train a physical AI model toward a specific objective (reconstruction, classification), the encoder learns a representational vocabulary that serves that objective by minimizing some cost. By that measure, many state-of-the-art models look more and more capable. They benchmark better and better.

It's tempting to take that as proof that their vocabularies also support the features and tasks we care about. But benchmarks are incomplete proxies. They mostly tell us how well, how cheaply, or how quickly a model reaches its training objective. A model can get real mileage from any number of vocabularies (both pizzerias in Post 3 sell pizza), so a benchmark doesn't tell us whether it also found steerable, generalizable, or debuggable structure along the way. We have to go looking for that, which means auditing the encoder against the tasks we actually want to do, as in the earlier posts.

That turns the question into one about budget. Every encoder has a limited amount of representational capacity (familiar from the superposition hypothesis in image and language models; Elhage et al., 2022). Is it spent on structure we can reuse and steer, or on structure that serves the training objective but gives us few levers? For audio, the earlier posts suggest that much of it goes to the second kind. This actually feels like a lukewarm budget decision. The structure we want is in there, but it gets increasingly tangled with training, so a lot of the capacity we paid for in compute, data and parameters increasingly buys us out of some (not all) meaningful structure. Having already paid, the least we can do is get more out of it, which is what Post 4 tried.

So, who should care about this? If your goal is plausible output (e.g., I just want to generate realistic audio), the texture-first vocabulary is fine. We're already there. You don't need access to individual parts to generate convincing sound, and none of this is a huge problem. If your goal is to change specific attributes, transfer across conditions, or intervene reliably, maybe representational budget allocation is something to think about.

## Questions worth asking of any sensory encoder

I can't say with certainty how much of this carries over to domains like touch. I can only speculate that perhaps it does. Imagine a robot using pure tactile encoders (like neuromorphic skins), rather than visual encoders. If the hypothesis above is right, and meaningful recurrent structure lives at the sub-signal level, but those encoders also tokenize the whole signal, they risk having the same problem as audio models. Perhaps this contributes to poor generalization, as a slip on a new object may land somewhere the policy has never seen, even though the slip itself is physically familiar. More data, as in audio, would then sample the existing whole-signal manifold more densely, so the robot is covered across more and more situations. But it would not improve generalization over sub-signal features. (I have not tested any of this. I'm just spitballing based on the audio results.)

This is just one small piece of the generalization puzzle, but if the hypotheses above are right, then it is worth thinking about. Many same questions apply here as in audio, and they're fairly cheap to ask:

- **Where does the recurring structure live, relative to the token?** If the parts you care about (a vibration mode, a contact resonance, a slip signature) are finer than what one token summarizes, the encoder has to expose them somehow, and it's worth checking that it does.

- **Does the thing you want to generalize over keep its direction across contexts?** Find its direction when it happens alone, then check whether that direction still holds when other things happen at the same time (Post 2). Testing it alone isn't enough, because alone, the part is the whole signal.

- **How does the trained encoder compare to an untrained copy?** In audio, the untrained copy was the more organized one, at least for parts (Post 3). An untrained or simple linear baseline shows what the architecture gives you for free and what training changes.

- **Does the structure have a known form?** Vibration modes, motor and gear frequencies and sampling rates are all known in advance. Where the form is known, a fixed reader on the frozen encoder may recover stable directions cheaply, without retraining (Post 4). Where it isn't (contact semantics, task goals), that's what learning is for.

In sum, this series argued that (1) learned encoders choose their own vocabulary, (2) that vocabulary can hide the recurring physical parts we care about, (3) we can measure how badly the parts are hidden, and (4) when those parts have a known form, we can sometimes un-hide them cheaply. I think these issues and questions matter most for embodied/physical intelligence systems, because generalization over recurrent structure is a big deal here. We tend to tokenize as we learn, hoping recurrent structure comes out in the process, but perhaps there's value in separating these (as many before me have argued; e.g., Ravanelli & Bengio, 2018; Engel et al., 2020; Zeghidour et al., 2021).

If you work on sensory encoders for robots, wearables or anything else that touches the physical world, I'd love to hear whether these questions turn up anything in your models. I plan to test this all with tactile data in the near future, to see what comes out of it. Hopefully I will prove myself wrong just enough to settle on a useful kernel of truth. More watermelon, less strawberry.

## References

- Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., et al. (2022). Toy models of superposition. *Transformer Circuits Thread*. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652)

- Engel, J., Hantrakul, L., Gu, C., & Roberts, A. (2020). DDSP: Differentiable digital signal processing. *ICLR*. [arXiv:2001.04643](https://arxiv.org/abs/2001.04643)

- Moravec, H. (1988). *Mind Children: The Future of Robot and Human Intelligence*. Harvard University Press.

- Ravanelli, M., & Bengio, Y. (2018). Speaker recognition from raw waveform with SincNet. *IEEE SLT*. [arXiv:1808.00158](https://arxiv.org/abs/1808.00158)

- Zeghidour, N., Teboul, O., de Chaumont Quitry, F., & Tagliasacchi, M. (2021). LEAF: A learnable frontend for audio classification. *ICLR*. [arXiv:2101.08596](https://arxiv.org/abs/2101.08596)
