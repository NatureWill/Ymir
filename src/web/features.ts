import { remotePolicyBrand } from '../policy/remote-policy/registry';
import type { HousingMode, Installation } from '../sim/contract';

// What the workbench offers and how it names and dresses it. A program that embeds the workbench states its own in
// the module YMIR_WORKBENCH names, which runs before the page.
export interface WorkbenchFeatures {
  // Whether Evaluate offers a task's teacher beside the model policy: the policy choice, the teacher's style, the
  // filter and the badge of the tasks that have one.
  teacher: boolean;
  // The decorative housing of the operator's Orbit view: always shown, shown or hidden by the operator, or absent.
  housingMode: HousingMode;
  // The look of the work surface, by the name of its maps, or an empty name for the surface's own color.
  tableLook: string;
  // The remote policy as the page names it and reaches it on its server.
  policyId: string;
  policyLabel: string;
  routePrefix: string;
  wsOrchestratePath: string;
  // The ids of the listed tasks the workbench shows, in place of all of them.
  builtinTaskIds?: string[];
}
// What the simulator's own workbench offers. The policy's names follow the brand in effect.
const defaults = (): WorkbenchFeatures => {
  const { id, label, routePrefix } = remotePolicyBrand();
  return {
    teacher: false,
    housingMode: 'always',
    tableLook: 'wood095',
    policyId: id,
    policyLabel: label,
    routePrefix,
    wsOrchestratePath: `/agent/${id}-orchestrate`,
  };
};
let installed: Partial<WorkbenchFeatures> = {},
  configured: Partial<WorkbenchFeatures> = {};
// States features in place of the defaults and of what the workcell profile gives. Later calls add to earlier ones.
export function configureWorkbench(partial: Partial<WorkbenchFeatures>): void {
  configured = { ...configured, ...partial };
}
// The dress the active workcell profile states, which the page reads from its installation as it starts: the
// housing's mode and the work surface's look. A profile without a look leaves the surface its own color.
export function applyInstallation({ housing, tableLook }: Pick<Installation, 'housing' | 'tableLook'>): void {
  installed = { ...(housing && { housingMode: housing.mode }), tableLook: tableLook ?? '' };
}
// The features in effect: what the program configured, then what the workcell profile states, then the defaults.
export function workbenchFeatures(): Readonly<WorkbenchFeatures> {
  return { ...defaults(), ...installed, ...configured };
}
