import { legalPositionKey as openingPositionKey } from '../chess/positionKey.ts';
import type { GameNode } from './gameTree.ts';

export type OpeningName = readonly [eco: string, name: string];
export type OpeningNameIndex = Record<string, OpeningName>;

export { openingPositionKey };

/** Walk backwards on the current line: never leak a later opening into an earlier ply.
 * Off-book continuations retain their last named position; variations use their own ancestry.
 */
export function openingNameAt(index: OpeningNameIndex, current: GameNode): OpeningName | null {
  for (let node: GameNode | null = current; node; node = node.parent) {
    const opening = index[openingPositionKey(node.fen)];
    if (opening) return opening;
  }
  return null;
}
