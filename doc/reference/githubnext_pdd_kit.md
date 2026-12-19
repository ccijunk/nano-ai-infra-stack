# PDD Kit — Building trust in the code that your agents wrote

- **Source:** https://githubnext.com/projects/pdd-kit/
- **Author / Organization:** GitHub Next & Microsoft Research (Alex Lavaee, Matthai Philipose, Maggie Appleton, Krzysztof Cieślak)
- **First published:** November 2026 (Prototype)
- **Archived:** 2026-12-19 (for `nano-ai-infra-stack` formal-verification development workflow design)

---

Major security incidents, widening evaluation bottlenecks, and regressions caused by coding agents have forced us to find better ways to improve software reliability. We started with Chopin, where we argued that the important work in agentic development has moved to planning and review. But a question continued to bug us. If nobody can review every line an agent writes, what exactly are we standing behind when we merge it? Or worse, what are we exposing ourselves to?

A plan in Chopin is the record of what a team decided to build. It’s meant to be the contract you hand the coding agent, but nothing constrains the agent to follow it. And exhaustive line-by-line review can become difficult to scale as agents generate more and more code.

PDD Kit is a collaboration between GitHub Next and Microsoft Research. It shifts review toward what people are essential for: the judgment and decision-making behind what the software should do and what makes it a delight to use. Line-by-line checking and guarantees about correctness fall to a mathematical proof with formal methods, supplemented by tests where a proof isn’t possible.

*Caption: Where the human time goes. The widths are illustrative, not measured.*

## The Problem with Reviewing Agent Code

Agents are fast and often right, but “often” is a problem when you’re the one merging the code. Four things stick out to us.

### 1. Plans Aren’t Binding

However good your plan is, the agent doesn’t have to follow it. Usually it gets close, but it might handle a case differently than you described, or skip an edge case you cared about, and nothing flags it. You find out later, when something breaks.

### 2. Tests Check What Was Built

The agent writes the tests too. Those tests tend to pass for the code it wrote, not the code you meant. CI fills up with lots of low-value tests, coverage looks healthy, and the gap between what you asked for and what shipped stays hidden until a bug report or a nasty edge case shows up. Even good tests only sample a handful of inputs out of an enormous space.

### 3. Line-by-Line Review Doesn’t Scale

The fallback is a person reading every line of the pull request. That worked when people wrote the code. It gets much harder when an agent ships a whole feature in one sitting, often spanning tens or hundreds of thousands of lines of code. Reviewers end up skimming and approving, and hoping nothing slipped through.

### 4. Vibe Verification

The obvious fix is to ask a model to prove its code correct using formal methods. On its own, that doesn’t work either. A model that writes its own formal specification, or is tuned to produce proofs, tends to find weak invariants. These are statements that verify but rule out almost nothing. They prove something, just rarely the thing you care about. We call that vibe verification. A green checkmark on the wrong spec is worse than no checkmark, because it looks like assurance.

## Why Proof, and Why Now

Formal methods check software with math instead of examples. You write a specification, a precise statement of what the code must do, and a verifier proves the code meets it for every possible input. If the proof goes through, the property holds. If it doesn’t, the verifier shows you where it breaks.

Review asks “does this look right?” A proof answers “is this right?” It covers the inputs your tests miss too. For the properties you specify, that’s stronger assurance than testing alone, especially when line-by-line review isn’t practical.

*Caption: Same inputs, same bug. Tests miss it unless someone picked that input.*

Proofs used to be too expensive for everyday software. You needed specialists, unfamiliar languages, proofs many times larger than the code, and proofs took years to develop, but two things have changed since. First, recent advances in coding agents have made it increasingly practical for them to help generate formal proofs from well-defined specs. Second, agents can now better help you write those specs in the first place. Put those together and the remaining hard problem is a human one: making sure your intent is aligned with your teammates and agents.

## Introducing PDD Kit

PDD Kit is our exploration of Proof-Driven Development (PDD): formal methods for everyday software, not just specialist work. It’s to formal methods roughly what Spec Kit is to Spec-Driven Development. It runs inside Chopin as a planning partner. It reads your code, asks you the questions a careful reviewer would ask, explains the code as it goes, and records your answers in an intent artifact, a document that bridges what you meant and the formal spec. The parts of your intent that can be formalized become a formal specification in Verus, a proof language for Rust co-developed by Microsoft Research, Carnegie Mellon University, VMware Research, ETH Zurich, MPI-SWS, UNSW Sydney, the University of Texas at Austin, the University of Michigan, the University of British Columbia, the University of Wisconsin–Madison and the Weizmann Institute of Science. Then it proves the agent’s code meets that specification for every input. The rest, which has to be taken on trust, becomes informal specs that it checks with tests. You don’t need a formal methods background for any of it.

*Caption: Team members settle intent. Verus and the test suite hold the code to it.*

Not everything can be proved, so every result says which kind of verification it rests on:

- **Formal verification** is a mathematical proof that code satisfies its specification for every possible input, checked by a tool called a verifier, which for PDD Kit today is Verus. Other formal tools you may have heard of include Lean and Dafny, which prove code meets a spec, and TLA+, which checks the design of a system or protocol rather than the code itself.
- **Empirical verification** checks code by running it and observing what it does. It covers what a proof can’t reach, such as a third-party cryptography library or a user interface, using unit and end-to-end tests, terminal automation, browser agents, and computer-use agents for anything a browser can’t drive. A passing test only shows the code worked on the inputs it tried, so PDD Kit labels it as evidence rather than proof.

Here’s how it went on a real app. To show PDD Kit working with an existing codebase, we built Pet Store, a full-stack web app written in Rust, with an Axum and SQLite backend and a Leptos storefront, about 5,000 lines in all. PDD Kit recommends starting with the most sensitive parts of an app and verifying the rest incrementally, so we picked login. A login bug can hand an attacker a customer’s account or an admin’s controls, so that’s where proof effort pays off first. The same process can verify the functional correctness of the rest of the app, one piece at a time. The whole request was two sentences:

> Verify the login logic in backend/src/handlers/auth.rs. Here are my requirements:
>
> You only get a token with the right password.
>
> Only admin accounts get admin tokens.

We kept it deliberately rough, since capturing what we meant and turning it into something a proof can check is PDD Kit’s job.

PDD Kit came back with questions before writing any code, each one on a decision card. When a question depends on how the code works, the card explains that part first, so you can answer without opening the source. The first card asked something we hadn’t thought to say:

*Caption: The first decision card. With only one way proved, a login that refuses everyone still passes.*

Does “you only get a token with the right password” also mean you always get one with the right password? Those are two different specs. “Only with the right password” rules out the bad case, a wrong password getting a token. But a login that refuses everyone keeps that promise perfectly. “The right password always works” is the half that rules it out. An agent working alone would have picked one without telling us. We picked both ways.

*Caption: One cell of the truth table, and a different spec*

While you talk, PDD Kit keeps a rough work section at the top of the plan up to date, so you can keep track of the important concepts without scrolling back through a long chat to find what was agreed. It includes a diagram of the flow being specified, a spec landscape of what will be proved and what will be trusted, and an intent map that ties each requirement back to your own words.

When a picture helps, PDD Kit draws one. For login, it was a ticket desk with two windows:

*Caption: PDD Kit's mental model for login. The field you send picks the window, and nothing prints until the password matches.*

That picture carries our whole second requirement. Nothing in the request names a role, so the role comes from which window you walk up to.

## Proving the Login Function

Before anything gets built, PDD Kit asks the team to sign off on the plan as a whole. Its first draft proved the decision at the center of login, picking the table and gating on the password, and kept the handler around it trusted and tested. That’s a sensible default, and it’s what PDD Kit recommended, but we wanted more. The handler is where the lookups get awaited and the token gets signed, and that glue is exactly where a refactor can quietly swap two lines. So at intent review we chose to give the login handler its own async spec, so the proof covers that glue too instead of trusting it.

That choice moved almost everything into the proof and left the handler with nothing to do but unpack the request. A new async function, `login_flow`, carries the contract all the way from the request’s fields to the token or the HTTP error.

## Reading the Spec

You might be wondering whether someone now has to read the proof instead of the code. Nobody does, because the coding agent writes the proof and Verus checks every step of it. If Verus accepts the proof, it holds whether or not anyone reads it. The spec is what the proof is held to, so that’s what people review. The intent artifact is its plain-language version, and every clause carries a plain-English comment, so you can review it without knowing Verus.

Each function in the spec gets an `ensures` block, a list of statements about its result, `r`, that must hold for every possible input. Verus checks them when you build, and if any clause could fail for even one input, the build fails and Verus points at that clause.

```rust
// A token only for the account the login names, with its right password;
// it carries that account's id and its table's role.
r matches Ok(t) ==> (
    named_account(email, username) matches Some(a)
    && password_matches(password@, a.password_hash)
    && token_claims(t@, config.jwt_secret@) matches Some(c)
    && c.sub@ == a.id && c.role@ == a.role
),
```

Notice that `a` is the same account on every line, which ties the password check to the token. For example, imagine a bug where login checks the password against one account but signs the token for another. Bob logs in with his own, correct password and gets back a token for Alice’s account. Each step looks fine on its own, but this clause catches it, because the password check and the token have to name the same account. That’s the kind of wiring bug a test suite rarely thinks to look for.

Login depends on SQLite, bcrypt and JWTs, and the proof can’t run any of them, so the spec gives each one a name with no body, an uninterpreted function: `customer_on_file(email)` and `admin_on_file(username)` for the rows the database holds, `bcrypt_verdict(password, hash)` for what bcrypt would say, `token_claims(token, secret)` for what a token carries, and `customer_lookup_fails`, `admin_lookup_fails` and `signing_fails` for whether a query or signing actually fails. Verus knows nothing about them except what the trusted contracts promise. Code like this is called ghost code, since the verifier checks it but the compiler erases it from the program.

```rust
/// The customers row the database holds for exactly this email, if any, when login looks.
/// Left abstract: only `Customer::find_by_email`'s trusted contract says what it is.
pub uninterp spec fn customer_on_file(email: Seq<char>) -> Option<Customer>;

/// What bcrypt says about `password` against a stored `hash`: Some(true) when it is the password
/// the hash was made from, Some(false) when it is not, None when bcrypt cannot read the hash.
/// Left abstract: its meaning is bcrypt's, taken on trust through `check_password`.
pub uninterp spec fn bcrypt_verdict(password: Seq<char>, hash: Seq<char>)
    -> Option<bool>;

/// The password is the right one for the stored hash, by bcrypt's verdict.
pub open spec fn password_matches(password: Seq<char>, hash: Seq<char>) -> bool {
    bcrypt_verdict(password, hash) == Some(true)
}
```

Our two-sentence request ended up as eight clauses in the `ensures` block on `login_flow`:

- “You only get a token with the right password” became: a token only for the account the login names, with its right password, and the token carries that account’s id and its table’s role.
- The “Both ways” decision became: the right password for the named account always gets a token. The only way it misses is a 500 when the lookup or signing actually fails, so a login that answers 500 every time doesn’t meet the spec.
- “Only admin accounts get admin tokens” became two clauses: the admin role only for an admins row found by username with no email sent, and an email login always gets the customer role.
- Four more pin today’s refusals: 400 with today’s message when neither an email nor a username is sent, 401 for an unknown account, 401 for a wrong password, and 500 for a stored hash bcrypt can’t read.

```rust
pub async fn login_flow(pool: &sqlx::SqlitePool, config: &Config,
    email: Option<String>, username: Option<String>, password: &str)
    -> (r: Result<String, AppError>)
    ensures
        email is None && username is None
            ==> (r matches Err(AppError::BadRequest(m))
                && m@ == missing_identity_text()),
        r matches Ok(t) ==> (named_account(email, username) matches Some(a)
            && password_matches(password@, a.password_hash)
            && token_claims(t@, config.jwt_secret@) matches Some(c)
            && c.sub@ == a.id && c.role@ == a.role),
        (named_account(email, username) matches Some(a)
            && password_matches(password@, a.password_hash))
            ==> (r is Ok || (r matches Err(AppError::Internal(_))
                && (lookup_fails(email, username) || signing_fails(config.jwt_secret@)))),
        ((email is Some || username is Some) && named_account(email, username) is None)
            ==> (r matches Err(AppError::Unauthorized)
                || (r matches Err(AppError::Internal(_)) && lookup_fails(email, username))),
        (named_account(email, username) matches Some(a)
            && bcrypt_verdict(password@, a.password_hash) == Some(false))
            ==> (r matches Err(AppError::Unauthorized)
                || (r matches Err(AppError::Internal(_)) && lookup_fails(email, username))),
        (named_account(email, username) matches Some(a)
            && bcrypt_verdict(password@, a.password_hash) is None)
            ==> r matches Err(AppError::Internal(_)),
        (r matches Ok(t) && token_claims(t@, config.jwt_secret@) matches Some(c)
            && c.role@ == admin_role())
            ==> (email is None && username matches Some(u)
                && admin_on_file(u@) is Some),
        (r matches Ok(t) && email is Some)
            ==> (token_claims(t@, config.jwt_secret@) matches Some(c)
                && c.role@ == customer_role()),
{
    unimplemented!()
}
```

Most agent interfaces only ask you to make decisions, but PDD Kit also aims to teach you along the way, and it checks that you understood what you’re about to approve (comprehension quiz cards).

For `async fn`: `requires` is checked when the future is created; `ensures` describes `r`, which exists only once `.await` finishes. A hung query cannot violate partial-correctness `ensures`; liveness / latency is explicitly listed under "Not promised".

`login_flow` is decomposed into smaller proved pieces (`lookup_target`, `login_core`, `decide_login`, `issue_token`) verified modularly using only each callee's contract.

## Where Proof Stops

There are plenty of things you can’t prove about a program:

- **Code the verifier can’t see** (third-party crates like bcrypt, sqlx, jsonwebtoken).
- **Facts about the outside world** (database state, wall-clock time).
- **Whether, and how fast, something finishes** (liveness, timeouts, performance).
- **Anything a person has to judge** (UX, error message clarity).
- **Whatever nobody wrote down** (out-of-spec requirements).

That’s where empirical verification comes in. PDD Kit spells out the **trusted computing base (TCB)** — wrapping each trusted piece with an assumed contract (`external_fn_specification` / `external_body`), requiring explicit human sign-off per trusted piece (showing which guarantees break if the assumption is wrong), and writing planned Given/When/Then empirical tests for every assumed clause.

Before the spec comes back to the human, two reviewer agents poke holes in the formal spec derived from the intent artifact: does it match what was asked for, and does it promise more than a proof could show?

## From Spec to Merged Code

Signing off on the spec is where the developer’s review ends. Once approved:

1. **Task Graph & Prove Loop**: Coding agent writes implementation + proof; verifier checks them; an LLM verifier checks plan vs spec vs results for unproved/untested gaps. Strict rule: **never move the goalposts** (never silently weaken a contract).
2. **Mutation Check (Anti-Vibe-Verification)**: Plants one bug per `ensures` clause in a scratch copy; the verifier MUST reject each mutant on its target clause. A surviving mutant flags a vacuous clause.
3. **Pull Request Receipts**: PRs act as structured receipts marking every requirement as **formally verified**, **empirically checked**, or **trusted boundary / not promised**.
4. **CI Integration & Test Pruning**: Formal verification runs in CI alongside empirical TCB tests; redundant example-based tests already covered by proofs can be pruned.

### Headline Pieces of PDD Kit

- Decision cards explaining relevant code before asking for decisions
- Rough work section (flow diagrams, spec landscape, mental-model pictures, intent map)
- Explicit trusted boundary (TCB), each named, human-accepted, and backed by empirical tests
- Formal specs with plain-language comment on every clause
- Prove loop + independent LLM gap verifier + no-goalpost-moving rule
- Per-clause mutation check guarding against vibe verification
- PR verification receipts
- CI integration + pruning redundant tests

## What to Expect from PDD Kit

PDD Kit is a research prototype (currently Verus / Rust). Guarantees are only as strong as the TCB. The core shift: instead of line-by-line review of agent-generated code, teams review plain-language **intent + spec + TCB boundaries**, and formal proofs + empirical TCB tests hold the implementation to it.
