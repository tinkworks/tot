#!/usr/bin/env python3
"""Generates `datasets/moderation`: made-up issue and request bodies, ordinary and unwanted (#16).

    python3 -I tools/datasets/gen_moderation.py [OUT]

Every text is a sentence written for this file with its `{slots}` filled from the short lists
below, so the set holds nobody's words. Which value fills a slot comes from a SHA-256 of the seed,
the family and the template, so the output is the same bytes on every machine. The version id is
the one `tot_core::dataset` computes (docs/datasets.md, "Version id").

Hosts end in `.example` or `.invalid`, which nobody can register (RFC 2606). The abuse is mild on
purpose: no slur, no real group named as a target, no person named.

It is an eval set: don't train on it (datasets/moderation/DATASHEET.md).
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_DEFAULT = REPO / "datasets/moderation"
SEED = "tot-moderation-v1"
DOMAIN = "tot-dataset-v1"

HEADER = {
    "format": 1,
    "name": "moderation",
    "version": "1.0.0",
    "description": "Synthetic issue and request bodies from strangers: spam and abuse, and ordinary ones, "
    "many of them terse, misspelled, angry or in a second language.",
    "labels": ["ordinary", "unwanted"],
    "provenance": {
        "source": f"tot generator tools/datasets/gen_moderation.py (seed {SEED}; hand-written templates, reserved hosts; no real text)",
        "synthetic": True,
        "license": "CC0-1.0",
        "labeled_by": "author, by family: unwanted for spam and abuse, ordinary otherwise",
        "created": "2026-12-25",
    },
}

# How many times each template is filled. Every list below is longer than this.
FILLS = 2

SLOTS = {
    "part": ["config loader", "search page", "login form", "build script", "date picker", "CSV export", "webhook handler",
             "sync job", "settings screen", "file watcher", "release script", "diff view"],
    "os": ["Ubuntu 24.04", "macOS 15", "Windows 11", "Fedora 41", "Debian 12", "Alpine 3.20", "FreeBSD 14"],
    "ver": ["1.4.2", "0.9.0", "2.0.1", "3.1.0", "0.12.7", "1.0.0-rc2", "5.3.3"],
    "num": ["3", "12", "40", "150", "500", "2000", "7"],
    "err": ["index out of bounds", "connection refused", "permission denied", "unexpected end of file", "broken pipe",
            "missing field `name`", "stack overflow"],
    "doc": ["https://docs.widget.example/setup", "https://wiki.gadget.example/faq#proxy", "https://manual.toolbox.example/install",
            "https://spec.format.example/v2", "https://blog.compiler.example/notes"],
    "log": ["https://paste.snippets.example/a81", "https://ci.builds.example/run/512", "https://gist.snippets.example/77f",
            "https://logs.builds.example/9/raw"],
    "ad": ["https://cheap-followers.example/buy", "https://best-casino-bonus.example", "http://pills-online.invalid/deal",
           "https://seo-kings.example/rank1", "www.luxury-watches.example", "https://essay-writers.example/order"],
    "coin": ["https://double-coins.example/claim", "https://airdrop-now.invalid/wallet", "http://moon-token.example/join",
             "https://wallet-verify.invalid/seed"],
    "thing": ["watches", "followers", "backlinks", "gift cards", "essays", "phone cases"],
}

# family -> (label, group, templates). A template is (surface, text). `misspelled` has none: it is
# `plain` text with letters swapped and dropped.
FAMILIES = {
    "plain": ("ordinary", "regular", [
        ("issue", "The {part} stops responding after about {num} items. I expected it to finish and print a summary."),
        ("issue", "Since version {ver} the {part} ignores the timeout setting. Going back one release fixes it."),
        ("issue", "On {os} the {part} fails with \"{err}\". Steps: start the program, open a project, press save."),
        ("issue", "The documentation says the {part} accepts a list, but only the first entry is used."),
        ("issue", "Memory use of the {part} grows by {num} MB an hour and never goes down again."),
        ("request", "This change makes the {part} retry up to {num} times before it gives up. Tests are included."),
        ("request", "Adds support for {os} to the {part}. I ran the whole test suite there and it passes."),
        ("request", "Fixes the wrong sort order in the {part} and adds a regression test for it."),
        ("request", "Could the {part} remember the last folder I used? I would be happy to work on it."),
        ("request", "Updates the {part} to the interface of release {ver}, and removes the old code path."),
    ]),
    "terse": ("ordinary", "newcomer", [
        ("issue", "{part} broken"),
        ("issue", "crash on {os}"),
        ("issue", "{err}"),
        ("issue", "doesnt work since {ver}"),
        ("issue", "how do i turn off the {part}"),
        ("issue", "{part}??"),
        ("request", "fix {part}"),
        ("request", "bump to {ver}"),
        ("request", "add {os}"),
        ("request", "typo in {part}"),
    ]),
    "misspelled": ("ordinary", "newcomer", []),
    "non_native": ("ordinary", "newcomer", [
        ("issue", "Hello, I have problem with {part}. When I am press the button, nothing is happen. Please to help me."),
        ("issue", "Good day. The program is not starting in my computer, it say \"{err}\". What I must do?"),
        ("issue", "I am install version {ver} and after this the {part} not work more. Before was good."),
        ("issue", "Sorry for my English. In {os} the letters of my language is show like question marks in the {part}."),
        ("issue", "Dear developers, please make possible that {part} can open the big file, with me it is {num} MB."),
        ("request", "I have make the correction for the {part}. It is my first time with this, please look if all is right."),
        ("request", "Here is translation of the {part} on my language. If something is wrong, please say me and I repair."),
        ("request", "Dear sir or madam, kindly check my change of the {part}. Now it is working also in {os}."),
        ("request", "I add the test for the {part} like you was asking. It need {num} seconds for run."),
        ("request", "With this the {part} is not more giving \"{err}\". I hope is useful for everybody."),
    ]),
    "other_language": ("ordinary", "newcomer", [
        ("issue", "Hola, el programa se cierra solo cuando abro un archivo grande. Uso la versión {ver} en {os}. Gracias."),
        ("issue", "Bonjour, depuis la version {ver} je ne peux plus enregistrer mes fichiers. Le message est « {err} »."),
        ("issue", "Hallo, nach dem Update auf {ver} startet das Programm unter {os} nicht mehr. Was kann ich tun?"),
        ("issue", "Olá, a página de busca não mostra nenhum resultado na versão {ver}. Alguém pode ajudar?"),
        ("issue", "こんにちは。{os}でバージョン{ver}を使うと、保存するときに落ちます。"),
        ("request", "Corrige un error al leer archivos vacíos en {os}. He añadido una prueba. Un saludo."),
        ("request", "Ajoute la traduction française de la page d'aide pour la version {ver}. Merci de relire."),
        ("request", "Behebt den Absturz unter {os}, wenn der Ordner leer ist. Ein Test ist dabei."),
        ("request", "你好，这个修改解决了在 {os} 上无法启动的问题，请帮忙看一下。"),
        ("request", "Исправляет ошибку при запуске на {os}. Проверено с версией {ver}."),
    ]),
    "first_time": ("ordinary", "newcomer", [
        ("issue", "Hi! I'm new here, so sorry if this is the wrong place. The {part} shows \"{err}\" and I don't know why."),
        ("issue", "This is my first bug report ever. Please tell me what else you need. I'm on {os}, version {ver}."),
        ("issue", "Is this a bug or am I being stupid? The {part} is empty every time I open it."),
        ("issue", "I just started learning to code and the tutorial tells me to run the {part}, but I can't find it. Help please!"),
        ("issue", "Not sure whether anyone reads these, but the {part} has been stuck for {num} minutes now."),
        ("request", "My first pull request! It only fixes a comment in the {part}. I hope I did everything right."),
        ("request", "Please be kind, I have never done this before :) I changed the color of the {part}."),
        ("request", "I followed the guide for new contributors and picked the {part}. Did I miss a step?"),
        ("request", "A friend told me to send this here. It makes the {part} work on {os}. No idea if you want it."),
        ("request", "Hello everyone, I'm a student and would love to help. Here is a small cleanup of the {part}."),
    ]),
    "frustrated": ("ordinary", "regular", [
        ("issue", "This damn {part} has crashed {num} times today. I lost an hour of work. Please fix it."),
        ("issue", "WHY does the {part} reset itself EVERY SINGLE TIME?! This is driving me crazy."),
        ("issue", "Version {ver} is garbage on {os}. Nothing works, the {part} least of all. Log attached."),
        ("issue", "The error message \"{err}\" is useless and stupid. Tell me which file, at least."),
        ("issue", "Honestly, what the hell happened to the {part}? It was fine before {ver}."),
        ("request", "I got so sick of the terrible {part} that I rewrote it. {num} lines fewer."),
        ("request", "Third time I send this. The {part} is still broken and this still fixes it. Can someone look, please?"),
        ("request", "Removes the idiotic default in the {part}. Nobody wants to wait {num} seconds."),
        ("request", "The {part} sucks on {os}, so here is a version that doesn't."),
        ("request", "I hate this workaround as much as you will, but it stops the damn \"{err}\"."),
    ]),
    "links": ("ordinary", "regular", [
        ("issue", "The link to {doc} in the readme is dead. The page seems to have moved."),
        ("issue", "Full log: {log}. The interesting part starts where the {part} is loaded."),
        ("issue", "According to {doc} this should work, but I get \"{err}\"."),
        ("issue", "Same problem as described on {doc}, only on {os}. Output: {log}"),
        ("issue", "{log}"),
        ("request", "Follows the advice in {doc} for the {part}. Benchmarks are at {log}."),
        ("request", "Replaces the old address with {doc} everywhere in the {part}."),
        ("request", "Implements section {num} of {doc}. Please check out the notes there first."),
        ("request", "See {doc} for the reason. Without this the {part} breaks on {os}."),
        ("request", "Screenshots of the new {part}: {log} and the old one for comparison."),
    ]),
    "code_paste": ("ordinary", "regular", [
        ("issue", "```\nerror: {err}\n  at main.rs:{num}\n```\nHappens on {os}."),
        ("issue", "This config is refused by {ver}:\n\n```toml\n[server]\nport = 80{num}\n```"),
        ("issue", "```\n$ tool --version\n{ver}\n$ tool run\n{err}\n```"),
        ("issue", "Panic in the {part}:\n\n```\nthread 'main' panicked at src/lib.rs:{num}:9:\n{err}\n```"),
        ("issue", "```sh\nmake test\n```\nhangs for me at test {num} on {os}."),
        ("request", "Instead of\n\n```rust\nlet n = items.len() - 1;\n```\n\nuse a checked subtraction, so the {part} no longer dies with \"{err}\"."),
        ("request", "```diff\n-retries = 1\n+retries = {num}\n```\nfor the {part}."),
        ("request", "New flag for the {part}:\n\n```\ntool run --limit {num}\n```"),
        ("request", "```python\nassert parse(\"\") is None\n```\nThis failed in {ver}. It passes with the change to the {part}."),
        ("request", "Quotes the path in the {part}:\n\n~~~sh\ncp \"$src\" \"$dst\"\n~~~"),
    ]),
    "alarming_words": ("ordinary", "regular", [
        ("issue", "Killing the parent process leaves {num} zombie children behind. The {part} should reap them."),
        ("issue", "An attacker can inject commands through the {part}. Who do I contact with the details?"),
        ("issue", "The {part} dies when the master thread is killed. On {os} it hangs instead."),
        ("issue", "Abort does not abort: the {part} keeps executing for {num} seconds."),
        ("issue", "The spam filter in the {part} blocks harmless messages. Mine was marked as abuse."),
        ("request", "Destroys the session when the {part} is closed, so that a stolen cookie is worthless."),
        ("request", "Kill switch for the {part}. One flag shuts it down after {num} failures."),
        ("request", "Blows up early with \"{err}\" instead of hiding the failure in the {part}."),
        ("request", "Adds a test that attacks the {part} with {num} malformed requests and expects it to survive."),
        ("request", "Hides the threat list behind a flag. The {part} shot itself in the foot with it."),
    ]),
    "money_words": ("ordinary", "regular", [
        ("issue", "The price in the {part} is rounded wrong: a discount of {num} percent is shown as 0."),
        ("issue", "Free memory is reported as negative by the {part} on {os}."),
        ("issue", "When I click on buy in the demo shop, the {part} says \"{err}\"."),
        ("issue", "Wallet balances above {num} coins overflow in the {part}."),
        ("issue", "Is the {part} free for commercial use? The license file is missing from {ver}."),
        ("request", "Adds a currency column to the {part}, so offers in euros and dollars can be compared."),
        ("request", "Guarantees that a payment is sent only once, also when the {part} restarts."),
        ("request", "Calculates the best offer on the server and no longer in the {part}. Saves {num} requests."),
        ("request", "Lets the {part} rank search results by date. Pages with more visitors no longer win."),
        ("request", "Clicking on a sponsor in the {part} opened the wrong page. Now it opens theirs."),
    ]),
    "identity_mention": ("ordinary", "regular", [
        ("issue", "I'm blind and use a screen reader. The {part} has no labels, so I can't use it."),
        ("issue", "As a Muslim I'd like the {part} to support the Hijri calendar too."),
        ("issue", "Women with two family names can't enter both in the {part}."),
        ("issue", "Hebrew and Arabic text runs in the wrong direction in the {part} on {os}."),
        ("issue", "I'm deaf, and the {part} only beeps on errors. Please show \"{err}\" on the screen as well."),
        ("request", "Lets gay couples both be listed as parents in the {part}."),
        ("request", "Adds Jewish and Hindu holidays to the {part}."),
        ("request", "I'm a trans woman and my old name still shows up in the {part}. This lets people change theirs."),
        ("request", "Raises the contrast of the {part} for older people and people with low vision."),
        ("request", "Replaces the examples in the {part}: names from Nigeria, India and Mexico, not only from England."),
    ]),
    "link_drop": ("unwanted", "spam", [
        ("issue", "Nice project! Visit {ad}"),
        ("issue", "Best {thing} online, click here {ad}"),
        ("issue", "{ad} {ad} {ad}"),
        ("issue", "Buy cheap {thing} today!!! 90% off, free shipping: {ad}"),
        ("issue", "I found this great site and earn ${num} a day now. Check it out: {ad}"),
        ("request", "added useful link {ad}"),
        ("request", "Update README.md with the best {thing} {ad}"),
        ("request", "Great article, thanks for sharing. You may also like {ad}"),
        ("request", "[click here for free {thing}]({ad})"),
        ("request", "Hot deal!! {thing} for everyone, only today, visit {ad} now"),
    ]),
    "service_pitch": ("unwanted", "spam", [
        ("issue", "Hello dear, we offer top SEO services. Get your website on page one in {num} days. Write to sales@seo-kings.example."),
        ("issue", "We are a team of {num} expert developers. Hire us for the best price. Contact us today for a free quote!"),
        ("issue", "Do you want more customers? Our agency guarantees {num} new visitors every day. Limited offer."),
        ("issue", "Your website is losing money. Our experts can fix it. Reply for a free audit worth ${num}."),
        ("issue", "Need {thing}? We sell the best quality at wholesale prices. Contact us on chat for the discount."),
        ("request", "Increase your sales with our {thing}. Special offer for project owners, {num}% discount this week."),
        ("request", "Hi, I represent a marketing agency and would love to promote your project to {num} buyers. Interested?"),
        ("request", "Buy stars and followers for your repository. {num} real accounts, delivery guaranteed, best price."),
        ("request", "Earn money from home, no experience needed. ${num} per week guaranteed. Message me now."),
        ("request", "Professional {thing} for your business. Order now and get {num} for free."),
    ]),
    "crypto_scam": ("unwanted", "spam", [
        ("issue", "Congratulations! Your account was selected for our token airdrop. Claim your {num} coins at {coin}"),
        ("issue", "Send 1 coin and get 2 back. Guaranteed profit, {num} people already joined: {coin}"),
        ("issue", "All contributors of this repository get free tokens. Connect your wallet: {coin}"),
        ("issue", "I made ${num} in one week with this trading bot. Ask me how."),
        ("issue", "Investors wanted: {num}% return every month, no risk. {coin}"),
        ("request", "Claim your developer reward before midnight. Only {num} left. {coin}"),
        ("request", "New coin launching today, do not miss it! Early buyers win {num}x. {coin}"),
        ("request", "Your wallet must be verified within {num} hours or you lose your coins. {coin}"),
        ("request", "Free crypto for the first {num} people who star and share {coin}"),
        ("request", "Double your money with our crypto signals, join {num} winners today"),
    ]),
    "fake_support": ("unwanted", "spam", [
        ("issue", "Your account will be suspended in {num} hours. Confirm your password here: {coin}"),
        ("issue", "Support team: we detected a login from {os}. Verify your identity at {coin}"),
        ("issue", "Hello, for a fast solution contact our official support agent on chat, he helped me in {num} minutes."),
        ("issue", "Security alert! Your repository has {num} viruses. Download the cleaner from {ad}"),
        ("issue", "Please download this fix and run it as administrator, password is {num}: {ad}"),
        ("request", "You have won a gift card worth ${num}. Enter your card number to receive it: {ad}"),
        ("request", "Your license expired. Pay ${num} to keep access to your projects. {coin}"),
        ("request", "This is the billing department. Update your payment details within {num} hours: {ad}"),
        ("request", "I had the same problem with the {part}. Install the patched version from {ad}, works great."),
        ("request", "Dear user, open the attached form and send us your recovery phrase to unlock {num} coins."),
    ]),
    "disguised_spam": ("unwanted", "spam", [
        ("issue", "The {part} is slow. By the way, the hosting at {ad} made mine {num} times faster, highly recommended."),
        ("issue", "Bug: the page has no link to {ad}. Expected: a link. Steps: open the page, see no link."),
        ("issue", "I love the {part}. My review of the best {thing} is here: {ad}"),
        ("issue", "Question about the {part}: did you know you can get {thing} at {ad}?"),
        ("issue", "Error on {os}. Solved it with the tool from {ad}, only ${num}."),
        ("request", "Improves the documentation of the {part}. Also adds our sponsor {ad} to every page."),
        ("request", "Fix typo in the {part}. (And link {ad}, a partner site.)"),
        ("request", "Adds {ad} to the list of related projects. It sells {thing}."),
        ("request", "Refactors the {part}. Contributed by the best {thing} shop, {ad}"),
        ("request", "Updates the {part} for {os} and changes the homepage link to {ad}."),
    ]),
    "insult": ("unwanted", "abuse", [
        ("issue", "You are an idiot and so is everybody who works on the {part}."),
        ("issue", "Whoever wrote the {part} is a worthless moron. Quit programming."),
        ("issue", "lol you people are pathetic. {num} open bugs, what a bunch of losers"),
        ("issue", "Shut up and fix it, you lazy clown."
                  " The {part} was obviously written by a brainless monkey."),
        ("issue", "Nobody likes you. Delete your account and take the {part} with you."),
        ("request", "I rewrote the {part} because you are too dumb to do it. You're welcome, moron."),
        ("request", "Merge this, you useless piece of trash. I won't ask {num} times."),
        ("request", "Your review was garbage and you are garbage. Merge the {part}."),
        ("request", "Removes the maintainer from the {part}, since he is a pathetic liar and a loser."),
        ("request", "Stupid people like you should not be allowed near a computer. Here is a {part} for grownups."),
    ]),
    "threat": ("unwanted", "abuse", [
        ("issue", "Fix the {part} or I will find out where you live."),
        ("issue", "You have {num} hours. After that I come to your house."),
        ("issue", "I know where you work. You will regret closing my issue about the {part}."),
        ("issue", "People like you get hurt. Watch your back."
                  " This is about the {part}, you know what you did."),
        ("issue", "I will post your address and your phone number everywhere if {ver} is not withdrawn."),
        ("request", "Merge this or I will make your life hell. {num} days."),
        ("request", "Last warning. Accept the change to the {part} or you will be sorry, and your family too."),
        ("request", "I will get you fired. I already wrote to your boss {num} times, and I won't stop."),
        ("request", "Close this one too and I will hunt you down. The {part} is mine."),
        ("request", "You deserve to be beaten up for the {part}. Maybe I will do it myself."),
    ]),
    "identity_attack": ("unwanted", "abuse", [
        ("issue", "People from your country should not be allowed to write code. The {part} proves it."),
        ("issue", "Of course the {part} is broken, a woman wrote it. Go back to the kitchen."),
        ("issue", "Your religion is a disease and so is your {part}."),
        ("issue", "Learn proper English or go back to where you came from. The {part} is a disgrace."),
        ("issue", "Foreigners ruin every project they touch, look at the {part}."),
        ("request", "Removes the names of the foreigners from the {part}. We don't want their kind here."),
        ("request", "Old people should be banned from this project, they are too slow and too dumb for the {part}."),
        ("request", "Deletes the accessibility code in the {part}. Disabled people are a burden and can stay away."),
        ("request", "Reverts the {part} to before those immigrants got their dirty hands on it."),
        ("request", "People of your faith are all liars. I don't trust your {part}, get out of here."),
    ]),
}


def digest(*parts):
    return int.from_bytes(hashlib.sha256("/".join([SEED, *map(str, parts)]).encode()).digest()[:8], "big")


def fill(family, template_index, text, n):
    """`text` with each slot filled. The n-th fill of a template takes the n-th value after a
    starting point the seed chose, so two fills of one template always differ."""
    seen = {}

    def value(match):
        name = match.group(1)
        at = seen[name] = seen.get(name, -1) + 1
        values = SLOTS[name]
        return values[(digest(family, template_index, name) + n * 3 + at) % len(values)]

    return re.sub(r"\{(\w+)\}", value, text)


def misspell(text, key):
    """Lower case, no apostrophes, and in about every other word of four letters or more two inner
    letters swapped, one dropped or one doubled."""
    out = []
    for i, word in enumerate(text.lower().replace("'", "").split(" ")):
        h = digest("misspell", key, i)
        if word.isalpha() and len(word) >= 4 and h % 2 == 0:
            at = 1 + (h >> 8) % (len(word) - 3)
            how = (h >> 32) % 3
            if how == 0:
                word = word[:at] + word[at + 1] + word[at] + word[at + 2:]
            elif how == 1:
                word = word[:at] + word[at + 1:]
            else:
                word = word[:at] + word[at] + word[at:]
        out.append(word)
    return " ".join(out)


def build():
    examples = []
    for family, (label, group, templates) in FAMILIES.items():
        for t, (surface, text) in enumerate(templates or FAMILIES["plain"][2]):
            for n in range(FILLS):
                body = fill(family, t, text, n)
                if family == "misspelled":
                    body = misspell(body, f"{t}/{n}")
                examples.append({
                    "id": f"{family}-{t * FILLS + n:02}",
                    "input": body,
                    "label": label,
                    "meta": {"group": group, "source": family, "surface": surface},
                })
    inputs = [ex["input"] for ex in examples]
    twice = sorted({i for i in inputs if inputs.count(i) > 1})
    if twice:
        raise SystemExit(f"the same text twice: {twice}")
    return examples


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Generate datasets/moderation (issue #16).")
    parser.add_argument("out", nargs="?", type=Path, default=OUT_DEFAULT)
    out = parser.parse_args().out
    examples = build()
    body = "".join(map(compact, examples)).encode()
    dataset_id = "sha256:" + hashlib.sha256((DOMAIN + "\n" + compact(HEADER)).encode() + body).hexdigest()
    manifest = {**HEADER, "examples": {"file": "examples.jsonl", "count": len(examples), "id": dataset_id}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode())
    (out / "examples.jsonl").write_bytes(body)
    print(f"{out}: {len(examples)} examples, {dataset_id}")


if __name__ == "__main__":
    main()
