from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from random import Random

from agents.brain import Action, Brain, Decision, RandomBrain
from agents.genome import Genome
from agents.human import Human, SocialHuman
from agents.social_memory import SocialMemory
from agents.learning import LearningBrain, Physiology
from agents.observation import Observation, SocialObservation, TileObservation
from config import Config, SocialConfig, SocialPolicyConfig, SocialLearningConfig, REPRODUCTIVE_TYPES
from simulation.cohorts import CohortSink, PerceptionCohorts
from simulation.communication_observer import CommunicationObserver, CommunicationSink
from simulation.vocal_learning_observer import VocalLearningObserver
from simulation.events import Event, EventSink
from simulation.statistics import Statistics, summarize_genomes, summarize_learning
from systems.communication import Communication
from systems.reproduction import Reproduction
from world.world import World

MOVEMENT = {
    Action.MOVE_NORTH: (0, -1),
    Action.MOVE_SOUTH: (0, 1),
    Action.MOVE_EAST: (1, 0),
    Action.MOVE_WEST: (-1, 0),
}


class Simulation:
    def __init__(self, config: Config, *, event_sink: EventSink | None = None,
                 cohort_sink: CohortSink | None = None, lineage_sink: EventSink | None = None,
                 communication_sink: CommunicationSink | None = None,
                 vocal_learning_observer: VocalLearningObserver | None = None,
                 brain_factory: Callable[[Random, Config], Brain] | None = None,
                 social_config: SocialConfig | None = None, social_sink=None,
                 social_policy: SocialPolicyConfig | None = None, social_policy_sink=None,
                 social_learning: SocialLearningConfig | None = None, social_learning_observer=None,
                 nuisance=None,resource_ecology=None,resource_observer=None,dynamic_resource=None,
                 physical_architecture: str = 'Q0', social_sham=None) -> None:
        self.config = config
        from config import ResourceEcologyConfig
        self.resource_ecology=resource_ecology if resource_ecology is not None else ResourceEcologyConfig()
        if not isinstance(self.resource_ecology,ResourceEcologyConfig):raise ValueError('resource_ecology must be ResourceEcologyConfig')
        self.resource_observer=resource_observer
        if resource_observer is not None and resource_observer is not social_learning_observer:
            raise ValueError('The resource observer must also be the physical learning observer')
        self.social_learning = social_learning if social_learning is not None else SocialLearningConfig()
        if not isinstance(self.social_learning, SocialLearningConfig):
            raise ValueError('social_learning must be a SocialLearningConfig')
        if physical_architecture not in ('Q0', 'Q1', 'Q1-choice-ablation'):
            raise ValueError('Unknown physical architecture')
        if physical_architecture == 'Q1-choice-ablation' and self.social_learning.mode != 'perception':
            raise ValueError('Q1 choice ablation requires the perception mode')
        if physical_architecture != 'Q0':
            if config.brain != 'learning' or brain_factory is not None or nuisance is not None:
                raise ValueError('Q1 requires the built-in learning brain without nuisance features')
            if social_learning_observer is not None and not getattr(social_learning_observer, 'supports_shared_physical', False):
                raise ValueError('Q1 requires a component-aware physical observer')
        if social_sham is not None:
            from agents.social_sham import ShamLearningBrain, ShamReference
            if not isinstance(social_sham, ShamReference):
                raise ValueError('social_sham must be a validated ShamReference')
            if physical_architecture != 'Q1' or self.social_learning.mode != 'perception':
                raise ValueError('Social sham requires Q1 with perception mode')
        self.nuisance=nuisance
        if nuisance is not None:
            from agents.nuisance import NuisanceConfig,NuisanceSource
            if not isinstance(nuisance,NuisanceConfig):raise ValueError('nuisance must be a NuisanceConfig')
            if self.social_learning.mode!='none' or config.brain!='learning' or brain_factory is not None:
                raise ValueError('Nuisance inputs require the built-in learning brain and social-learning mode none')
            if social_learning_observer is not None and not getattr(social_learning_observer,'supports_nuisance',False):
                raise ValueError('Nuisance diagnostics require the versioned controls observer')
            self._nuisance_source=NuisanceSource(nuisance)
        if self.social_learning.mode != 'none' and (config.brain != 'learning' or brain_factory is not None):
            raise ValueError('Social learning inputs require the built-in learning brain')
        self.social_learning_observer = social_learning_observer
        if social_learning_observer is not None and config.brain != 'learning':
            raise ValueError('Physical learning diagnostics require learning brains')
        self.social_policy = social_policy
        if social_policy is not None and not isinstance(social_policy, SocialPolicyConfig):
            raise ValueError('social_policy must be a SocialPolicyConfig')
        self.social_config = social_config if social_config is not None else SocialConfig()
        if not isinstance(self.social_config, SocialConfig):
            raise ValueError('social_config must be a SocialConfig')
        if self.social_learning.mode == 'memory' and not self.social_config.social_memory_enabled:
            raise ValueError('Memory learning input requires social memory enabled')
        self._social_vision = self.social_config.social_memory_enabled or self.social_learning.mode != 'none'
        if social_sink is not None and not self.social_config.social_memory_enabled:
            raise ValueError('Social recording requires social_memory_enabled')
        if social_policy_sink is not None and social_sink is not None:
            raise ValueError('Choose legacy social CSV or versioned policy diagnostics')
        if (social_policy_sink is not None or social_policy is not None and not social_policy.legacy) and not self.social_config.social_memory_enabled:
            raise ValueError('Memory policy requires social memory enabled')
        if social_sink is not None and social_policy is not None and not social_policy.legacy:
            raise ValueError('Nonlegacy policies require --social-policy-csv, not legacy social CSV')
        from simulation.social_observer import SocialObserver
        from world.social_index import SocialIndex
        self.social_observer = SocialObserver(self.social_config, social_sink) if social_sink is not None else None
        if social_policy_sink is not None:
            from simulation.social_policy_observer import PolicyObserver
            self.social_observer = PolicyObserver(self.social_config,social_policy,social_policy_sink)
        self._social_index = SocialIndex() if self._social_vision and not config.reproduction_enabled else None
        self._social_active = False
        self.event_sink = event_sink
        self.cohort_sink = cohort_sink
        self.lineage_sink = lineage_sink
        self.cohorts = PerceptionCohorts() if cohort_sink is not None else None
        self.communication_observer = CommunicationObserver(config, communication_sink) if communication_sink is not None else None
        self.vocal_learning_observer = vocal_learning_observer
        if brain_factory is None:
            if social_sham is not None:
                # Factory invocations are in deterministic agent creation order,
                # including births. The stream ID never enters a Q key.
                from itertools import count
                sham_streams = count()
                brain_factory = lambda rng, cfg: ShamLearningBrain(rng, cfg, social_sham, next(sham_streams))
            elif physical_architecture != 'Q0':
                from agents.shared_learning import ChoiceAblatedBrain, SharedLearningBrain
                learner = ChoiceAblatedBrain if physical_architecture == 'Q1-choice-ablation' else SharedLearningBrain
                brain_factory = lambda rng, cfg: learner(rng, cfg, self.social_learning.mode)
            elif nuisance is not None:
                from agents.nuisance import NuisanceBrain
                brain_factory=lambda rng,cfg:NuisanceBrain(rng,cfg,self._nuisance_source.new_channel())
            elif self.social_learning.mode != 'none':
                from agents.social_learning import SocialLearningBrain
                brain_factory = lambda rng, cfg: SocialLearningBrain(rng,cfg,self.social_learning.mode)
            else:
                brain_factory = LearningBrain if config.brain == "learning" else RandomBrain
        self.brain_factory = brain_factory
        seed = config.random_seed
        # Named streams isolate world generation, placement, ordering, and brains.
        self.world = World.generate(config, Random(f"{seed}:world"))
        self.resource_system=None
        if dynamic_resource is not None:
            from world.dynamic_resources import DynamicResourceConfig, DynamicResourceEcology
            if not isinstance(dynamic_resource, DynamicResourceConfig):
                raise ValueError('dynamic_resource must be DynamicResourceConfig')
            if dynamic_resource.interval is not None:
                if dynamic_resource.horizon < config.max_ticks:
                    raise ValueError('Dynamic schedule must cover configured max_ticks')
                self.resource_system = DynamicResourceEcology(config, self.resource_ecology, dynamic_resource)
                self.resource_system.initialize(self.world)
        if self.resource_system is None and not self.resource_ecology.legacy:
            from world.resource_ecology import ResourceEcology
            self.resource_system=ResourceEcology(config,self.resource_ecology)
            self.resource_system.initialize(self.world)
        spawn_rng = Random(f"{seed}:spawn")
        self._order_rng = Random(f"{seed}:order")
        self._offspring_rng = Random(f"{seed}:offspring")
        self._inheritance_rng = Random(f"{seed}:inheritance")
        self._mutation_rng = Random(f"{seed}:mutation")
        self._food_rng = Random(f"{seed}:regeneration:food")
        self._water_rng = Random(f"{seed}:regeneration:water")
        self.reproduction = Reproduction(config, Random(f"{seed}:partners"))
        founder_genome = Genome.founder(config)
        self.agents = [
            self._new_human(
                id=agent_id,
                x=spawn_rng.randrange(config.world_width),
                y=spawn_rng.randrange(config.world_height),
                brain=brain_factory(Random(f"{seed}:brain:{agent_id}"), config),
                reproductive_type=spawn_rng.choice(REPRODUCTIVE_TYPES),
                energy=config.initial_energy,
                genome=founder_genome,
            )
            for agent_id in range(config.initial_population)
        ]
        self._next_id = config.initial_population
        self.communication = Communication(config.signal_vocab_size, config.hearing_radius, config.auditory_masking_ratio)
        self.tick = 0
        self.statistics = Statistics(tick=0, population=self.population,
                                     **summarize_genomes(self.agents), **summarize_learning(self.agents))
        if self.event_sink is not None or self.lineage_sink is not None:
            started = Event(0, "run_started", details={"config": asdict(config), "founder_genome": founder_genome,
                                                      "auditory_schema_version": 3})
            if self.event_sink is not None:
                self.event_sink(started)
            if self.lineage_sink is not None:
                self.lineage_sink(started)
                for human in self.agents:
                    self.lineage_sink(Event(0, "founder", agent_id=human.id, x=human.x, y=human.y,
                                            details={"generation": 0, "birth_tick": 0, "genome": human.genome}))
        if self.cohorts is not None:
            self.cohort_sink(self.cohorts.snapshot(0, self.agents))
        if self.social_observer is not None:
            for human in self.agents:
                self.social_observer.life(0, human, 'founder')
            self.social_observer.tick_end(self.statistics)
        if self.social_learning_observer is not None:
            if self.resource_observer is not None:self.resource_observer.bind(self)
            self.social_learning_observer.tick_end(self)
        elif self.resource_observer is not None:
            self.resource_observer.bind(self)

    @classmethod
    def create_default(
        cls, seed: int | None = None, *, config: Config | None = None,
        event_sink: EventSink | None = None,
        cohort_sink: CohortSink | None = None, lineage_sink: EventSink | None = None,
        communication_sink: CommunicationSink | None = None,
        vocal_learning_observer: VocalLearningObserver | None = None,
        brain_factory: Callable[[Random, Config], Brain] | None = None,
        social_config: SocialConfig | None = None, social_sink=None,
        social_policy: SocialPolicyConfig | None = None, social_policy_sink=None,
        social_learning: SocialLearningConfig | None = None, social_learning_observer=None,
        nuisance=None,resource_ecology=None,resource_observer=None,dynamic_resource=None,
        physical_architecture: str = 'Q0', social_sham=None,
    ) -> Simulation:
        settings = config if config is not None else Config()
        if seed is not None:
            settings = replace(settings, random_seed=seed)
        return cls(settings, event_sink=event_sink, cohort_sink=cohort_sink,
                   lineage_sink=lineage_sink, communication_sink=communication_sink,
                   vocal_learning_observer=vocal_learning_observer, brain_factory=brain_factory,
                   social_config=social_config, social_sink=social_sink,
                   social_policy=social_policy, social_policy_sink=social_policy_sink,
                   social_learning=social_learning,social_learning_observer=social_learning_observer,nuisance=nuisance,
                   resource_ecology=resource_ecology,resource_observer=resource_observer,dynamic_resource=dynamic_resource,
                   physical_architecture=physical_architecture, social_sham=social_sham)

    def _new_human(self, **state):
        if self.social_config.social_memory_enabled and self.social_policy is not None and not self.social_policy.legacy:
            from agents.social_memory_policy import make_memory
            return SocialHuman(**state,social_memory=make_memory(self.social_config,self.social_policy))
        if self.social_config.social_memory_enabled:
            return SocialHuman(**state, social_memory=SocialMemory(
                self.social_config.social_memory_capacity, self.social_config.social_reunion_min_absence_ticks))
        return Human(**state)

    @property
    def population(self) -> int:
        return len(self.agents)

    def observe(self, human: Human) -> Observation:
        return self._decision_observation(human,self._observe(human))

    def _decision_observation(self, human, observation):
        if self.nuisance is not None:
            from agents.nuisance import NuisanceObservation,NonstationaryNuisanceChannel
            channel=human.brain.nuisance_channel
            token=channel.preview(self.tick) if isinstance(channel,NonstationaryNuisanceChannel) else channel.token
            return NuisanceObservation(observation.tick,observation.tiles,observation.auditory,token)
        if self.social_learning.mode == 'none':
            return observation
        from agents.social_learning import extract,learning_observation
        return learning_observation(observation,extract(observation.individuals,getattr(human,'social_memory',None),
                                   include_memory=self.social_learning.mode == 'memory'))

    def _observe(self, human: Human) -> Observation:
        tiles = tuple(
            TileObservation(x - human.x, y - human.y, tile.food, tile.water)
            for x, y, tile in self.world.nearby_tiles(human.x, human.y, human.genome.perception_radius)
        )
        auditory = self.communication.perceive(human.id, human.x, human.y)
        if self._social_vision:
            if self._social_active:
                index = self.reproduction if self.config.reproduction_enabled else self._social_index
            else:
                # Diagnostic observation outside a step must remain read-only,
                # including when a caller has edited initial positions.
                from world.social_index import SocialIndex
                index = SocialIndex()
                index.begin_tick(self.agents)
            return SocialObservation(self.tick, tiles, auditory, index.visible(human))
        return Observation(self.tick, tiles, auditory)

    def _execute(self, human: Human, action: Action) -> tuple[bool, int, int]:
        """Return action success and the food/water units actually consumed."""
        if action in MOVEMENT:
            x, y = human.x, human.y
            moved = self.world.move(human, *MOVEMENT[action])
            if moved and self.config.reproduction_enabled:
                self.reproduction.moved(human, x, y)
            elif moved and self._social_active and self._social_index is not None:
                self._social_index.moved(human, x, y)
            return moved, 0, 0
        if action is Action.EAT:
            food = self.world.consume_food(human.x, human.y)
            human.hunger = max(0, human.hunger - food * self.config.food_hunger_relief)
            human.energy = min(self.config.max_energy, human.energy + food * self.config.food_energy_gain)
            return bool(food), food, 0
        if action is Action.DRINK:
            water = self.world.consume_water(human.x, human.y)
            human.thirst = max(0, human.thirst - water * self.config.water_thirst_relief)
            return bool(water), 0, water
        return True, 0, 0  # WAIT

    def _offspring(self, a: Human, b: Human) -> Human:
        child_id = self._next_id
        self._next_id += 1
        return self._new_human(
            id=child_id, x=a.x, y=a.y,
            brain=self.brain_factory(Random(f"{self.config.random_seed}:brain:{child_id}"), self.config),
            reproductive_type=self._offspring_rng.choice(REPRODUCTIVE_TYPES),
            hunger=self.config.offspring_hunger, thirst=self.config.offspring_thirst,
            energy=self.config.offspring_energy,
            genome=Genome.inherit(a.genome, b.genome, self.config, self._inheritance_rng, self._mutation_rng),
            parent_a_id=a.id, parent_b_id=b.id,
            generation=max(a.generation, b.generation) + 1, birth_tick=self.tick,
        )

    def step(self) -> Statistics:
        """Advance once; an extinct simulation is a no-op. No history is retained."""
        if not self.agents:
            return self.statistics
        self.tick += 1
        if self.cohorts is not None:
            self.cohorts.begin_tick()
        if self.resource_observer is not None:self.resource_observer.before_regeneration(self)
        if self.resource_system is None:
            food_regenerated, water_regenerated = self.world.regenerate(self.config, self._food_rng, self._water_rng)
        else:
            food_regenerated, water_regenerated = self.resource_system.regenerate(self.world,self._food_rng,self._water_rng)
        if self.resource_observer is not None:self.resource_observer.after_regeneration(self,food_regenerated,water_regenerated)
        if self.communication_observer is not None:
            self.communication_observer.begin_tick(self.agents)
        order = list(self.agents)
        self._order_rng.shuffle(order)
        if self.config.reproduction_enabled:
            self.reproduction.begin_tick(order)
        if self._social_index is not None:
            self._social_index.begin_tick(order)
        self._social_active = self._social_vision
        deaths = food_consumed = water_consumed = signals_emitted = 0
        reproduction_attempts = population_limit_blocks = 0
        learning_updates = exploratory_actions = exploitative_actions = 0
        death_causes = {"starvation": 0, "dehydration": 0, "old_age": 0, "energy": 0}
        newborns = []

        for human in order:
            if self.nuisance is not None:
                from agents.nuisance import NonstationaryNuisanceChannel
                channel=human.brain.nuisance_channel
                if isinstance(channel,NonstationaryNuisanceChannel):channel.advance(self.tick)
                else:channel.advance()
            learner = human.brain if isinstance(human.brain, LearningBrain) else None
            previous_updates = learner.learning_updates if learner is not None else 0
            observation = self.observe(human) if self.social_learning.mode == 'none' and self.nuisance is None else self._observe(human)
            decision_observation = self._decision_observation(human,observation)
            if self.social_learning_observer is not None:
                self.social_learning_observer.begin(human,observation,self.tick)
            if self.social_config.social_memory_enabled:
                social_update = human.social_memory.observe(
                    tuple(i.individual_id for i in observation.individuals), self.tick,
                    capture=self.social_observer is not None)
                if self.social_observer is not None:
                    self.social_observer.observation(self.tick, human, social_update, observation)
            if self.event_sink is not None:
                previous_vocal_updates = learner.vocal_learning_updates if learner is not None else 0
                start_x, start_y = human.x, human.y
                before = {"age": human.age, "hunger": human.hunger,
                          "thirst": human.thirst, "energy": human.energy}
            if self.vocal_learning_observer is not None:
                self.vocal_learning_observer.begin(human, self.tick)
            decision = human.brain.choose_action(human, decision_observation)
            if self.vocal_learning_observer is not None and (learner is None or not learner.learning_controls_vocalization):
                self.vocal_learning_observer.not_applicable()
            if not isinstance(decision, Decision) or not isinstance(decision.action, Action):
                raise ValueError("Brains must return a Decision containing an Action")
            if decision.signal_id is not None:
                self.communication.validate_signal(decision.signal_id)
            if self.communication_observer is not None:
                self.communication_observer.decision(human, observation, decision)
            if self.cohorts is not None:
                self.cohorts.action(human, decision.action)

            reproduction_failure = None
            if decision.action is Action.REPRODUCE:
                reproduction_attempts += 1
                partner = self.reproduction.partner_for(human, self.tick)
                success, food, water = False, 0, 0
                if partner is None:
                    reproduction_failure = "ineligible_or_no_partner"
                elif (self.config.max_population is not None
                      and self.population - deaths + len(newborns) >= self.config.max_population):
                    population_limit_blocks += 1
                    reproduction_failure = "population_limit"
                else:
                    newborns.append(self._offspring(human, partner))
                    self.reproduction.charge(human, partner, self.tick)
                    success = True
                    if self.cohorts is not None:
                        self.cohorts.birth(human, partner, newborns[-1])
                if not success and self.cohorts is not None:
                    self.cohorts.failure(human)
            else:
                success, food, water = self._execute(human, decision.action)
            food_consumed += food
            water_consumed += water
            if decision.signal_id is not None:
                self.communication.emit(decision.signal_id, human.id, human.x, human.y)
                signals_emitted += 1
            cause = human.update_physiology(self.config)
            deaths += int(cause is not None)
            if cause is not None:
                death_causes[cause] += 1
                if self.social_observer is not None:
                    self.social_observer.life(self.tick, human, 'death', cause)
                if self.cohorts is not None:
                    self.cohorts.death(human, cause)
                if self.lineage_sink is not None:
                    self.lineage_sink(Event(self.tick, "death", agent_id=human.id, x=human.x, y=human.y,
                                            details={"death_cause": cause, "genome_at_death": human.genome,
                                                     "birth_tick": human.birth_tick, "generation": human.generation}))
            observe_outcome = getattr(human.brain, "observe_outcome", None)
            if observe_outcome is not None:
                observe_outcome(Physiology.capture(human))
            if self.resource_observer is not None:
                self.resource_observer.resource_outcome(human,decision,cause,food,water,success)
            if self.social_learning_observer is not None:
                self.social_learning_observer.outcome(human,decision,cause)
            if self.vocal_learning_observer is not None and cause is not None:
                self.vocal_learning_observer.end_agent(human, self.tick, "death")
            if learner is not None:
                learning_updates += learner.learning_updates - previous_updates
                exploratory_actions += int(learner.last_exploratory)
                exploitative_actions += int(not learner.last_exploratory)

            if self.event_sink is not None:
                self.event_sink(Event(
                    tick=self.tick, kind="agent_step", agent_id=human.id,
                    x=start_x, y=start_y,
                    details={
                        "before": before, "observation": decision_observation,
                        "auditory_diagnostics": self.communication.diagnostics(human.id, start_x, start_y, self.tick),
                        "auditory_resolution": self.communication.resolution_diagnostics(human.id, start_x, start_y),
                        **({"auditory_learning": learner.auditory_diagnostics(self.tick)} if learner is not None else {}),
                        **({"vocal_learning": {**learner.vocal_diagnostics(),
                                               "updates_this_turn": learner.vocal_learning_updates - previous_vocal_updates}}
                           if learner is not None else {}),
                        "action": decision.action.value, "action_succeeded": success,
                        "signal_emitted": decision.signal_id,
                        "food_consumed": food, "water_consumed": water,
                        "after": {"x": human.x, "y": human.y, "age": human.age,
                                  "hunger": human.hunger, "thirst": human.thirst,
                                  "energy": human.energy, "alive": human.alive},
                        "death_cause": cause,
                        "reproduction_failure": reproduction_failure,
                        **({"learning": {"reward": learner.last_reward,
                                         "exploratory": learner.last_exploratory,
                                         "updates": learner.learning_updates,
                                         "memory_size": learner.memory_size}} if learner is not None else {}),
                    },
                ))

        self.agents = [human for human in self.agents if human.alive]
        self.agents.extend(newborns)
        self.reproduction.clear()
        self._social_active = False
        if self._social_index is not None:
            self._social_index.clear()
        if self.social_observer is not None:
            for child in newborns:
                self.social_observer.life(self.tick, child, 'birth')
        if self.event_sink is not None or self.lineage_sink is not None:
            for child in newborns:
                birth = Event(
                    tick=self.tick, kind="birth", agent_id=child.id, x=child.x, y=child.y,
                    details={"child_id": child.id, "parent_a_id": child.parent_a_id,
                             "parent_b_id": child.parent_b_id, "generation": child.generation,
                             "child_genome": child.genome, "reproductive_type": child.reproductive_type,
                             "hunger": child.hunger, "thirst": child.thirst, "energy": child.energy},
                )
                if self.event_sink is not None:
                    self.event_sink(birth)
                if self.lineage_sink is not None:
                    self.lineage_sink(birth)
        self.communication.advance()
        previous = self.statistics
        self.statistics = Statistics(
            tick=self.tick, population=self.population,
            total_learning_updates=previous.total_learning_updates + learning_updates,
            exploratory_actions=previous.exploratory_actions + exploratory_actions,
            exploitative_actions=previous.exploitative_actions + exploitative_actions,
            deaths=previous.deaths + deaths,
            food_consumed=previous.food_consumed + food_consumed,
            water_consumed=previous.water_consumed + water_consumed,
            signals_emitted=previous.signals_emitted + signals_emitted,
            births=previous.births + len(newborns),
            highest_generation=max(previous.highest_generation, max((h.generation for h in newborns), default=0)),
            reproduction_attempts=previous.reproduction_attempts + reproduction_attempts,
            successful_reproductions=previous.successful_reproductions + len(newborns),
            population_limit_blocks=previous.population_limit_blocks + population_limit_blocks,
            food_regenerated=previous.food_regenerated + food_regenerated,
            water_regenerated=previous.water_regenerated + water_regenerated,
            starvation_deaths=previous.starvation_deaths + death_causes["starvation"],
            dehydration_deaths=previous.dehydration_deaths + death_causes["dehydration"],
            old_age_deaths=previous.old_age_deaths + death_causes["old_age"],
            energy_deaths=previous.energy_deaths + death_causes["energy"],
            **summarize_genomes(self.agents),
            **summarize_learning(self.agents),
        )
        assert self.population == self.config.initial_population + self.statistics.births - self.statistics.deaths
        if self.cohorts is not None:
            self.cohort_sink(self.cohorts.snapshot(self.tick, self.agents))
        if self.social_observer is not None:
            self.social_observer.tick_end(self.statistics)
        if self.social_learning_observer is not None:
            self.social_learning_observer.tick_end(self)
        return self.statistics

    def print_status(self) -> None:
        stats = self.statistics
        print(
            f"tick={stats.tick} population={stats.population} deaths={stats.deaths} "
            f"food_consumed={stats.food_consumed} water_consumed={stats.water_consumed} "
            f"signals_emitted={stats.signals_emitted} births={stats.births} "
            f"highest_generation={stats.highest_generation} reproduction_attempts={stats.reproduction_attempts} "
            f"population_limit_blocks={stats.population_limit_blocks}"
        )
