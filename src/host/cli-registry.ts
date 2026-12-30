import { resolve } from 'node:path';

// What a program that embeds the simulator adds to its command line and its workbench server. The program imports
// the module that registers these and then calls runCli, or names that module in YMIR_HOST_EXTENSIONS. This module
// imports nothing of the host, so a registration never loads the host before the program has set it up.

// What a registered command or handler is run with.
export interface CliContext {
  // The script the command line runs: the embedding program's, or the simulator's own.
  entry: string;
  // The simulator's root directory.
  coreRoot: string;
}
export interface CliCommandSpec {
  // One line for `sim help`: the command's arguments and what it does.
  help: string;
  // Runs the command with the arguments after its name. What it resolves with is printed as one line of JSON, and
  // nothing is printed for undefined.
  run: (args: string[], ctx: CliContext) => Promise<unknown>;
}
// The routes a program adds to the workbench server, asked before the server's own. A request it does not answer
// falls through.
export type ExtraRoutes = (request: Request, url: URL) => Promise<Response | undefined>;

const cliName = /^[a-z][a-z0-9-]{0,31}$/;
const commands = new Map<string, CliCommandSpec>();
const replays: { handles: (inputPath: string) => boolean; run: CliCommandSpec['run'] }[] = [];
const routes: ExtraRoutes[] = [];

// Adds a command under `name`, or replaces the one registered under it. A registered command runs in place of a
// command of the simulator's that has its name.
export function registerCliCommand(name: string, spec: CliCommandSpec): void {
  if (!cliName.test(name) || name === 'help') throw new Error(`Invalid command name ${name}`);
  commands.set(name, spec);
}
export function cliCommand(name: string): CliCommandSpec | undefined {
  return commands.get(name);
}
// The registered commands by name, in the order registered.
export function cliCommands(): Record<string, CliCommandSpec> {
  return Object.fromEntries(commands);
}
// Adds a handler of `sim replay` for the inputs the predicate takes, as a recording of another form than the
// simulator's. It runs with the arguments after `replay`. The handler registered last is asked first.
export function registerReplayHandler(
  predicate: (inputPath: string) => boolean,
  run: (args: string[], ctx: CliContext) => Promise<unknown>
): void {
  replays.unshift({ handles: predicate, run });
}
export function replayHandler(inputPath: string): CliCommandSpec['run'] | undefined {
  return replays.find(({ handles }) => handles(inputPath))?.run;
}
// Adds routes to every workbench server this process starts.
export function registerServerRoutes(extra: ExtraRoutes): void {
  routes.push(extra);
}
// The registered routes as one: the first that answers a request answers it.
export function serverRoutes(): ExtraRoutes | undefined {
  if (!routes.length) return undefined;
  return async (request, url) => {
    for (const extra of routes) {
      const reply = await extra(request, url);
      if (reply) return reply;
    }
  };
}

let loaded: Promise<void> | undefined;
// Imports the modules YMIR_HOST_EXTENSIONS lists, separated by colons, once per process and in order. Each registers
// what it adds as it loads. A command line and a workbench server call this before they read the active workcell
// profile, so an extension may register what that profile names.
export function loadHostExtensions(): Promise<void> {
  return (loaded ??= (async () => {
    for (const module of (process.env.YMIR_HOST_EXTENSIONS ?? '').split(':').filter(Boolean))
      await import(resolve(module));
  })());
}
