$ErrorActionPreference = 'Stop'

$out = Join-Path (Split-Path $PSScriptRoot -Parent) 'data\anchor_sentences.csv'
$clipUrl = 'https://github.com/openai/CLIP/blob/main/data/prompts.md'
$clipPaper = 'https://arxiv.org/abs/2103.00020'
$audioSetUrl = 'https://research.google.com/audioset/ontology/index.html'
$clapUrl = 'https://github.com/LAION-AI/CLAP/blob/main/class_labels/audioset_fsd50k_class_labels_indices.json'
$clapPaper = 'https://arxiv.org/abs/2211.06687'
$cmcrUrl = 'https://arxiv.org/abs/2305.14381'

# Each family contributes a balanced Cartesian product: 8 scenes x 8 entities x 5 events = 320.
# The first 5096 rows are the requested full set; the deterministic order makes prefixes usable
# for the 512/1024/2048/5096 ablations in Project A.
$families = @(
    @{id='F01'; name='human_speech'; visual='person, face, mouth, microphone, indoor or outdoor scene'; audio='speech, conversation, narration, shout, whisper, crowd voice';
      scenes=@('a quiet room','a busy street','a classroom','a small theater','a public station','a home kitchen','an outdoor gathering','a recording studio');
      entities=@('a single speaker','two people','a child','an older person','a presenter','a group of friends','a person at a microphone','a distant crowd');
      events=@('is speaking clearly','is having a conversation','is telling a story','is calling out loudly','is whispering softly');
      sounds=@('a clear human voice','overlapping voices','a spoken narration','a loud human call','a soft whisper')},
    @{id='F02'; name='singing_and_vocal_music'; visual='singer, performer, choir, stage, musical performance'; audio='singing, choir, humming, chanting, rapping, vocal music';
      scenes=@('a concert stage','a rehearsal room','a church interior','a street performance','a music festival','a small studio','a school auditorium','a living room');
      entities=@('a solo singer','a female vocalist','a male vocalist','a child singer','a choir','a rapper','a humming performer','a group of singers');
      events=@('is singing a melody','is practicing a vocal line','is singing with accompaniment','is chanting together','is performing a rhythmic vocal passage');
      sounds=@('a sung melody','a rehearsed vocal line','singing with accompaniment','a group chant','rhythmic vocal music')},
    @{id='F03'; name='domestic_animals'; visual='dog, cat, horse, farm animal, pet, animal body'; audio='bark, meow, purr, neigh, moo, animal vocalization';
      scenes=@('a living room','a farmyard','a stable','a backyard','a pet clinic','a village road','a fenced field','a household patio');
      entities=@('a dog','a cat','a horse','a cow','a goat','a sheep','a pig','a group of pets');
      events=@('is barking repeatedly','is meowing nearby','is moving across the ground','is calling to another animal','is feeding in the yard');
      sounds=@('repeated barking','a nearby meow','animal footsteps','an animal call','animals moving and feeding')},
    @{id='F04'; name='wildlife_birds_and_insects'; visual='bird, insect, frog, snake, wildlife, natural habitat'; audio='bird call, chirp, crow, owl, insect buzz, frog croak, animal call';
      scenes=@('a forest edge','a wetland','a garden','a tropical canopy','a rural field','a pond at dusk','a nature reserve','a meadow');
      entities=@('a songbird','a crow','an owl','a frog','a cricket','a bee','a flock of birds','a wild animal');
      events=@('is calling from a tree','is flying above the scene','is moving through vegetation','is calling at dusk','is buzzing near flowers');
      sounds=@('a bird call','wings moving overhead','rustling wildlife','an evening animal call','an insect buzz')},
    @{id='F05'; name='weather_and_wind'; visual='clouds, rain, storm, wind, sky, landscape'; audio='wind, rain, thunder, storm, rustling leaves, weather ambience';
      scenes=@('an open countryside','a city street','a forest path','a beach','a mountain valley','a residential neighborhood','a cloudy sky','a campsite');
      entities=@('dark clouds','falling rain','strong wind','wet tree branches','a distant storm','leaves in the breeze','a rain-covered window','a landscape under clouds');
      events=@('is moving across the sky','is falling steadily','is blowing through the scene','is shaking in the wind','is approaching from far away');
      sounds=@('a cloudy weather ambience','steady rainfall','wind moving through the area','leaves rustling in a breeze','distant thunder')},
    @{id='F06'; name='water_and_natural_flow'; visual='ocean, river, waterfall, stream, waves, splash, liquid'; audio='water, waves, surf, stream, waterfall, splash, drip, gurgle';
      scenes=@('a rocky coastline','a river bank','a waterfall','a quiet pond','a harbor','a bathroom','a rainy sidewalk','a mountain stream');
      entities=@('ocean waves','a flowing river','a waterfall','a small stream','water in a basin','a breaking wave','rainwater on pavement','a boat on water');
      events=@('is flowing over rocks','is breaking against the shore','is falling into a pool','is moving downstream','is splashing against a surface');
      sounds=@('rolling surf','flowing water','falling water','a small stream','water splashing on a surface')},
    @{id='F07'; name='fire_explosion_and_thermal_events'; visual='fire, flame, smoke, explosion, fireworks, burning object'; audio='fire crackle, explosion, boom, fireworks, firecracker, eruption';
      scenes=@('a campfire at night','a kitchen stove','an industrial site','a fireworks display','a dry landscape','a street celebration','a controlled laboratory scene','a distant horizon');
      entities=@('a small flame','burning wood','thick smoke','fireworks','a sudden explosion','a glowing ember','a burst of sparks','a distant eruption');
      events=@('is burning steadily','is producing smoke','is bursting into sparks','is expanding rapidly','is glowing in the darkness');
      sounds=@('a steady fire crackle','smoke and burning debris','a burst of fireworks','a sudden explosion','a distant volcanic boom')},
    @{id='F08'; name='instrumental_music'; visual='guitar, piano, drums, violin, brass, orchestra, musician'; audio='music, musical instrument, guitar, piano, drum, violin, trumpet, orchestra';
      scenes=@('a concert hall','a jazz club','a rehearsal studio','a street corner','a recording booth','a school music room','a festival stage','a home studio');
      entities=@('an acoustic guitar','a piano','a drum kit','a violin','a trumpet','an orchestra','an electronic synthesizer','a small band');
      events=@('is playing a steady rhythm','is performing a melody','is being played by a musician','is accompanying other instruments','is building a musical passage');
      sounds=@('strummed guitar','a piano melody','a steady drum rhythm','bowed strings','a brass melody')},
    @{id='F09'; name='road_vehicles_and_traffic'; visual='car, bus, truck, motorcycle, bicycle, road, traffic'; audio='vehicle, engine, car horn, traffic noise, siren, tire squeal';
      scenes=@('a city intersection','a highway','a residential street','a parking lot','a race track','a rural road','a bus stop','a traffic jam');
      entities=@('a passenger car','a city bus','a delivery truck','a motorcycle','a bicycle','several vehicles','an emergency vehicle','a race car');
      events=@('is passing along the road','is starting its engine','is stopping at an intersection','is accelerating away','is moving through traffic');
      sounds=@('road traffic','an engine starting','a vehicle stopping','an accelerating engine','busy roadway noise')},
    @{id='F10'; name='air_rail_and_water_transport'; visual='airplane, helicopter, train, subway, ship, boat, station'; audio='aircraft engine, train, train whistle, subway, ship horn, boat engine';
      scenes=@('an airport runway','a railway platform','an underground station','a harbor','an open sea','a rural railway','a city skyline','a transport terminal');
      entities=@('a passenger airplane','a helicopter','a passenger train','a subway train','a ship','a small motorboat','a sailboat','a train station');
      events=@('is moving across the scene','is arriving at the platform','is departing from the station','is passing overhead','is traveling through the area');
      sounds=@('an aircraft engine','a train approaching','a subway in motion','a ship horn','a motorboat engine')},
    @{id='F11'; name='machines_tools_and_engines'; visual='machine, drill, saw, lawn mower, chainsaw, factory, mechanism'; audio='engine, drill, saw, power tool, gears, machine, motor, mechanical noise';
      scenes=@('a workshop','a factory floor','a construction site','a garage','a garden','a repair bench','a machine room','a woodworking shop');
      entities=@('a power drill','a circular saw','a lawn mower','a chainsaw','a sewing machine','a heavy engine','a mechanical fan','a set of gears');
      events=@('is operating continuously','is cutting through material','is starting up','is rotating at high speed','is running under load');
      sounds=@('a running power tool','a saw cutting material','a motor starting','a high-speed mechanism','a heavy machine under load')},
    @{id='F12'; name='household_and_daily_actions'; visual='door, kitchen, dishes, typing, telephone, bathroom, household object'; audio='door slam, knock, dishes, typing, telephone, water tap, vacuum cleaner, alarm';
      scenes=@('a home kitchen','an office','a hallway','a bathroom','a bedroom','a dining room','a small workshop','a living room');
      entities=@('a closing door','dishes on a table','a computer keyboard','a ringing telephone','a running faucet','a vacuum cleaner','an alarm clock','a drawer');
      events=@('is being opened and closed','is making repeated contact sounds','is being used by a person','is moving in the room','is producing a regular signal');
      sounds=@('a door closing','dishes being handled','typing on a keyboard','a telephone ringing','running tap water')},
    @{id='F13'; name='impacts_breaking_and_materials'; visual='glass, wood, metal, impact, breaking, collision, object motion'; audio='bang, crash, smash, crack, breaking, thump, clang, clatter';
      scenes=@('a kitchen floor','a construction area','a sports court','a warehouse','a road accident scene','a workshop','a stage set','a laboratory bench');
      entities=@('a glass object','a wooden board','a metal container','a falling box','two colliding objects','a dropped tool','a bouncing ball','a stack of materials');
      events=@('is falling onto a surface','is striking another object','is breaking apart','is sliding across the floor','is bouncing repeatedly');
      sounds=@('a sharp impact','wood cracking','metal striking metal','a heavy object falling','a ball bouncing')},
    @{id='F14'; name='human_movement_and_sport'; visual='walking, running, jumping, ball, athlete, crowd, exercise'; audio='footsteps, running, cheering, applause, ball bounce, whistle, crowd';
      scenes=@('a sports field','a running track','a gymnasium','a playground','a city sidewalk','a stadium','a basketball court','a dance studio');
      entities=@('a runner','a walking person','an athlete','a group of children','a basketball player','a cheering crowd','a dancer','a person exercising');
      events=@('is walking across the scene','is running quickly','is jumping into the air','is throwing or catching a ball','is moving in a repeated exercise');
      sounds=@('rhythmic footsteps','fast running steps','a jump and landing','a bouncing ball','people cheering')},
    @{id='F15'; name='public_social_group_activity'; visual='crowd, people, meeting, ceremony, public space, audience'; audio='crowd, applause, cheering, chatter, speech noise, children playing';
      scenes=@('a public square','a classroom','a conference room','a stadium','a market','a train station','a celebration','a playground');
      entities=@('a large crowd','a small audience','people in conversation','children playing together','a public speaker','a group at a ceremony','customers in a market','spectators');
      events=@('is gathering in one place','is talking over background noise','is reacting to an event','is moving through the space','is watching a performance');
      sounds=@('crowd ambience','overlapping chatter','children playing','a public announcement','applause and cheering')},
    @{id='F16'; name='indoor_outdoor_acoustic_scenes'; visual='room, hall, street, landscape, architecture, empty space, environment'; audio='silence, room ambience, reverberation, echo, environmental noise, static, field recording';
      scenes=@('a small empty room','a large concert hall','a public building','an urban street','a rural landscape','a forest clearing','an underground passage','an open field');
      entities=@('an empty interior','a reflective hall','a quiet corridor','an urban environment','a rural environment','a field recording setup','a distant landscape','an open space');
      events=@('contains a quiet atmosphere','carries sound with strong reverberation','creates a short echo','has a steady background noise','is recorded without a dominant foreground event');
      sounds=@('near silence','reverberant room ambience','a short echo','urban environmental noise','a natural field recording')}
)

$templates = @(
    'A clear scene shows {0} {1} in {2}, accompanied by {3}.',
    'In {2}, {0} is {1}; the recording contains {3}.',
    'The visual scene contains {0} engaged in {1} in {2}, with {3} audible.',
    'A natural audio-visual description of {2}: {0} is {1}, producing {3}.',
    'The image depicts {0} {1} in {2}, while the sound suggests {3}.',
    'A short clip from {2} shows {0} {1} and includes {3}.',
    'The scene is {2}; {0} {1} with {3} in the background.',
    'Both modalities describe {0} {1} in {2}, with {3} as the main acoustic cue.'
)

$rows = [System.Collections.Generic.List[object]]::new()
$i = 0
foreach ($f in $families) {
    for ($s=0; $s -lt $f.scenes.Count; $s++) {
        for ($e=0; $e -lt $f.entities.Count; $e++) {
            for ($a=0; $a -lt $f.events.Count; $a++) {
                $i++
                $template = $templates[($i - 1) % $templates.Count]
                $verb = $f.events[$a] -replace '^is\s+', ''
                $text = [string]::Format($template, $f.entities[$e], $verb, $f.scenes[$s], $f.sounds[$a])
                $rows.Add([pscustomobject]@{
                    anchor_id = ('A{0:D4}' -f $i)
                    fit_order = $i
                    anchor_set = if ($i -le 512) {'512'} elseif ($i -le 1024) {'512|1024'} elseif ($i -le 2048) {'512|1024|2048'} else {'512|1024|2048|5096'}
                    language = 'en'
                    text_en = $text
                    semantic_family_id = $f.id
                    semantic_family = $f.name
                    visual_axes = $f.visual
                    audio_axes = $f.audio
                    scene_context = $f.scenes[$s]
                    entity = $f.entities[$e]
                    visual_action = $verb
                    acoustic_event = $f.sounds[$a]
                    prompt_template = ($i - 1) % $templates.Count
                    anchor_block = 'base'
                    source_taxonomy = 'CLIP visual concepts + AudioSet/CLAP sound events'
                    source_refs = "$clipUrl; $clipPaper; $audioSetUrl; $clapUrl; $clapPaper; $cmcrUrl"
                    selection_policy = 'Synthetic compositional anchor; no AVE/Flickr-SoundNet caption or test class name intentionally copied.'
                    fit_role = 'fit_and_validation_candidate'
                    notes = 'Use the same text string for CLIP text encoding and CLAP text encoding; L2-normalize embeddings before fitting.'
                })
            }
        }
    }
}

# Interleave families so every prefix used in the ablation spans the full semantic space.
$byFamily = @{}
foreach ($f in $families) { $byFamily[$f.id] = [System.Collections.Generic.List[object]]::new() }
foreach ($r in $rows) { $byFamily[$r.semantic_family_id].Add($r) }
$balanced = [System.Collections.Generic.List[object]]::new()
for ($round=0; $round -lt 320; $round++) {
    foreach ($f in $families) {
        if ($round -lt $byFamily[$f.id].Count) { $balanced.Add($byFamily[$f.id][$round]) }
    }
}
$baseRows = @($balanced | Select-Object -First 5096)
for ($j=0; $j -lt $baseRows.Count; $j++) {
    $n = $j + 1
    $baseRows[$j].fit_order = $n
    $baseRows[$j].anchor_id = ('A{0:D5}' -f $n)
    $baseRows[$j].anchor_set = if ($n -le 512) {'512'} elseif ($n -le 1024) {'512|1024'} elseif ($n -le 2048) {'512|1024|2048'} else {'512|1024|2048|5096'}
}

# Add a second block of 5096 paraphrased compositional anchors.
$supplementalTemplates = @(
    'An audio-visual example from {2} presents {0} {1}; the dominant sound is {3}.',
    'The scene at {2} includes {0} {1}, and one can hear {3}.',
    'A recording made in {2} captures {0} while {1}; it contains {3}.',
    'The visible event is {0} {1} in {2}, paired with the acoustic cue {3}.',
    'In this {2} example, the viewer sees {0} {1} and hears {3}.',
    'The image and sound jointly indicate {0} {1} in {2}, especially {3}.',
    'A multimodal observation of {2} shows {0} {1}; the background includes {3}.',
    'The main subject is {0} {1} in {2}, with {3} providing the audio context.'
)
$supplemental = [System.Collections.Generic.List[object]]::new()
foreach ($r in $baseRows) {
    $k = $supplemental.Count
    $template = $supplementalTemplates[$k % $supplementalTemplates.Count]
    $supplemental.Add([pscustomobject]@{
        anchor_id = ''
        fit_order = 0
        anchor_set = '10192'
        language = $r.language
        text_en = [string]::Format($template, $r.entity, $r.visual_action, $r.scene_context, $r.acoustic_event)
        semantic_family_id = $r.semantic_family_id
        semantic_family = $r.semantic_family
        visual_axes = $r.visual_axes
        audio_axes = $r.audio_axes
        scene_context = $r.scene_context
        entity = $r.entity
        visual_action = $r.visual_action
        acoustic_event = $r.acoustic_event
        prompt_template = ('S{0}' -f ($k % $supplementalTemplates.Count))
        anchor_block = 'supplemental'
        source_taxonomy = $r.source_taxonomy
        source_refs = $r.source_refs
        selection_policy = 'Synthetic paraphrased compositional anchor; no AVE/Flickr-SoundNet caption or test class name intentionally copied.'
        fit_role = $r.fit_role
        notes = 'Supplemental block. Use the same text string for CLIP and CLAP text encoding; L2-normalize embeddings before fitting.'
    })
}
$rows = @($baseRows) + @($supplemental)
for ($j=5096; $j -lt $rows.Count; $j++) {
    $n = $j + 1
    $rows[$j].fit_order = $n
    $rows[$j].anchor_id = ('A{0:D5}' -f $n)
}

$rows | Export-Csv -LiteralPath $out -NoTypeInformation -Encoding utf8BOM
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $out).Hash
Write-Output ("Wrote {0} anchors to {1}" -f $rows.Count, $out)
Write-Output ("SHA256 {0}" -f $hash)
